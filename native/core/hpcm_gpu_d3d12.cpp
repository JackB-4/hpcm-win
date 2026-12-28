// Hyper-Optimized Universal Direct3D 12 HLSL SM 6.4 GPU Engine for LIC-HPCM v2.1+.
// Works on NVIDIA, AMD (RDNA/Vega dGPU & iGPU), and Intel (Arc / Iris Xe / UHD) using ONLY built-in d3d12.dll + dxgi.dll!
// Features:
//   - Auto-detects integrated GPUs (UMA) for iGPU-optimal 64x64 low-LDS tiling & compact scratch buffers
//   - FP16 activations inside g_a & g_s (2x lower memory bandwidth — huge win on iGPUs & dGPUs!)
//   - Zero-stall single-submission GPU encode & overlapped GPU cross_attn + CPU rANS decode
//   - 100% BIT-EXACT deterministic FP32/INT8 entropy network (CUDA <-> D3D12 <-> CPU interchangeable!)
#define NOMINMAX
#pragma fp_contract(off)

#include "../include/hpcm_engine.h"
#include "../include/hpcm_profile.h"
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

struct GpuBuf {
    ComPtr<ID3D12Resource> res;
    uint64_t bytes = 0;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    uint8_t* mapped = nullptr; // persistently mapped for UPLOAD / READBACK heaps
};

struct GpuQLinear {
    uint32_t N = 0, K = 0;
    D3D12_GPU_VIRTUAL_ADDRESS w_va = 0, s_va = 0, ws_va = 0, b_va = 0;
};

struct GpuPConvRB {
    uint32_t C = 0, N1 = 0;
    GpuQLinear pconv, c1, c2;
};

struct GpuDWConvRB {
    uint32_t C = 0;
    D3D12_GPU_VIRTUAL_ADDRESS dw_w_va = 0, dw_b_va = 0;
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
        if (fence_ && queue_) {
            wait_for_fence(fence_val_);
        }
        if (staging_up_.res && staging_up_.mapped) staging_up_.res->Unmap(0, nullptr);
        if (staging_rb_.res && staging_rb_.mapped) staging_rb_.res->Unmap(0, nullptr);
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
                D3D12_FEATURE_DATA_SHADER_MODEL sm = { D3D_SHADER_MODEL_6_4 };
                if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) &&
                    sm.HighestShaderModel >= D3D_SHADER_MODEL_6_4) {
                    D3D12_FEATURE_DATA_ARCHITECTURE1 arch = {};
                    if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch)))) {
                        is_uma_ = (arch.UMA != FALSE);
                    }
                    vendor_id_ = desc.VendorId;
                    if (std::getenv("HPCM_FORCE_IGPU")) is_uma_ = true;
                    if (const char* et = std::getenv("HPCM_D3D12_TILE")) {
                        if (std::strcmp(et, "64") == 0) force_tile_ = 64;
                        else if (std::strcmp(et, "128") == 0) force_tile_ = 128;
                    }
                    dev_name_ = wide_to_utf8(desc.Description) + (is_uma_ ? " (D3D12 SM6.4 iGPU)" : " (D3D12 SM6.4)");
                    break;
                }
                dev_.Reset();
            }
        }
        if (!dev_) { err = "No Direct3D 12 Shader Model 6.4+ hardware GPU found"; return false; }

        D3D12_COMMAND_QUEUE_DESC qd = {};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_)))) { err = "CreateCommandQueue failed"; return false; }
        for (int i = 0; i < 2; ++i) {
            if (FAILED(dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc_[i])))) {
                err = "CreateCommandAllocator failed"; return false;
            }
            alloc_fence_[i] = 0;
        }
        if (FAILED(dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc_[0].Get(), nullptr, IID_PPV_ARGS(&cmd_)))) {
            err = "CreateCommandList failed"; return false;
        }
        if (FAILED(dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)))) { err = "CreateFence failed"; return false; }
        fence_ev_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);

        // Shared root signature (36 DWORDs <= 64 DWORD limit):
        // [0]: 12x 32-bit constants (b0)
        // [1..9]: 9 Root SRVs (t0..t8)
        // [10..12]: 3 Root UAVs (u0..u2)
        D3D12_ROOT_PARAMETER rps[13] = {};
        rps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        rps[0].Constants = {0, 0, 12};
        for (UINT i = 0; i < 9; ++i) {
            rps[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
            rps[1 + i].Descriptor = {i, 0};
        }
        for (UINT i = 0; i < 3; ++i) {
            rps[10 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
            rps[10 + i].Descriptor = {i, 0};
        }
        D3D12_ROOT_SIGNATURE_DESC rsd = {13, rps, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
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
        if (!make_pso(cs_quant_act_64_dxil,        cs_quant_act_64_dxil_size,        pso_q64_)     ||
            !make_pso(cs_quant_act_256_dxil,       cs_quant_act_256_dxil_size,       pso_q256_)    ||
            !make_pso(cs_gemm_i8_128_dxil,         cs_gemm_i8_128_dxil_size,         pso_gemm128_) ||
            !make_pso(cs_gemm_i8_64_dxil,          cs_gemm_i8_64_dxil_size,          pso_gemm64_)  ||
            !make_pso(cs_im2col_quant_pconv_dxil,  cs_im2col_quant_pconv_dxil_size,  pso_im2colq_) ||
            !make_pso(cs_merge_quant_pconv_dxil,   cs_merge_quant_pconv_dxil_size,   pso_mergeq_)  ||
            !make_pso(cs_pack2x2_quant_dxil,       cs_pack2x2_quant_dxil_size,       pso_pack2q_)  ||
            !make_pso(cs_unpack_2x2_dxil,          cs_unpack_2x2_dxil_size,          pso_unpack2_) ||
            !make_pso(cs_concat960_quant_dxil,     cs_concat960_quant_dxil_size,     pso_cat960q_) ||
            !make_pso(cs_dwconv3x3_quant_960_dxil, cs_dwconv3x3_quant_960_dxil_size, pso_dw960q_)  ||
            !make_pso(cs_conv4x4_down_u8_f16_dxil, cs_conv4x4_down_u8_f16_dxil_size, pso_conv4_)   ||
            !make_pso(cs_deconv4x4_up_u8_f16_dxil, cs_deconv4x4_up_u8_f16_dxil_size, pso_deconv4_) ||
            !make_pso(cs_cross_attn_dxil,          cs_cross_attn_dxil_size,          pso_attn_)    ||
            !make_pso(cs_extract_s1_ctx_dxil,      cs_extract_s1_ctx_dxil_size,      pso_exts1_)   ||
            !make_pso(cs_extract_y_s1_s2_dxil,     cs_extract_y_s1_s2_dxil_size,     pso_exty_)    ||
            !make_pso(cs_trans_s1_to_s2_dxil,      cs_trans_s1_to_s2_dxil_size,      pso_tr12_)    ||
            !make_pso(cs_trans_s2_to_s3_dxil,      cs_trans_s2_to_s3_dxil_size,      pso_tr23_)    ||
            !make_pso(cs_encode_step_dxil,         cs_encode_step_dxil_size,         pso_encstep_) ||
            !make_pso(cs_gather_step_sidx_dxil,    cs_gather_step_sidx_dxil_size,    pso_gathsidx_)||
            !make_pso(cs_scatter_yq_add_mn_dxil,   cs_scatter_yq_add_mn_dxil_size,   pso_scatyq_)  ||
            !make_pso(cs_zero_u4_dxil,             cs_zero_u4_dxil_size,             pso_zero_)) {
            err = "CreateComputePipelineState failed (driver may not support SM 6.4)";
            return false;
        }

        if (!upload_all_weights(err)) return false;
        return true;
    }

    bool is_gpu() const override { return true; }
    std::string device_name() const override { return dev_name_; }

    // ---- Low-level D3D12 Helpers ----

    void wait_for_fence(uint64_t val) {
        if (val == 0 || fence_->GetCompletedValue() >= val) return;
        fence_->SetEventOnCompletion(val, fence_ev_);
        WaitForSingleObject(fence_ev_, INFINITE);
    }

    bool alloc_buf(GpuBuf& b, uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
        uint64_t sz = align256(std::max<uint64_t>(bytes, 256));
        if (b.res && b.bytes >= sz) return true;
        if (b.res) {
            if (b.mapped) { b.res->Unmap(0, nullptr); b.mapped = nullptr; }
            retired_.push_back(b.res);
        }
        D3D12_HEAP_PROPERTIES hp = {}; hp.Type = heap;
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = sz; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = flags;
        ComPtr<ID3D12Resource> res;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&res)))) return false;
        b.res = res; b.bytes = sz; b.va = res->GetGPUVirtualAddress(); b.mapped = nullptr;
        if (heap == D3D12_HEAP_TYPE_UPLOAD || heap == D3D12_HEAP_TYPE_READBACK) {
            void* p = nullptr;
            D3D12_RANGE rr = {0, 0};
            if (SUCCEEDED(res->Map(0, (heap == D3D12_HEAP_TYPE_UPLOAD) ? &rr : nullptr, &p))) {
                b.mapped = static_cast<uint8_t*>(p);
            }
        }
        return true;
    }

    bool ensure_gpu_buf(GpuBuf& b, uint64_t bytes) {
        if (bytes > 0x7FFFFF00ull) return false;
        return alloc_buf(b, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    void uav_barrier() {
        D3D12_RESOURCE_BARRIER bar = {};
        bar.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        cmd_->ResourceBarrier(1, &bar);
    }

    // Submit current command list asynchronously (NO CPU wait!), switch to alternate allocator for overlap!
    uint64_t submit_async() {
        cmd_->Close();
        ID3D12CommandList* lists[] = { cmd_.Get() };
        queue_->ExecuteCommandLists(1, lists);
        ++fence_val_;
        queue_->Signal(fence_.Get(), fence_val_);
        alloc_fence_[cur_alloc_] = fence_val_;
        uint64_t submitted = fence_val_;

        // Switch to the other allocator (only wait if THAT older allocator hasn't finished yet)
        cur_alloc_ ^= 1;
        wait_for_fence(alloc_fence_[cur_alloc_]);
        alloc_[cur_alloc_]->Reset();
        cmd_->Reset(alloc_[cur_alloc_].Get(), nullptr);
        cmd_->SetComputeRootSignature(rs_.Get());
        return submitted;
    }

    void flush_and_wait() {
        uint64_t f = submit_async();
        wait_for_fence(f);
        retired_.clear();
        up_cursor_ = 0;
    }

    void upload_to_gpu(GpuBuf& dst, const void* data, uint64_t bytes) {
        uint64_t aligned = align256(bytes);
        if (!staging_up_.res || up_cursor_ + aligned > staging_up_.bytes) {
            if (staging_up_.res && up_cursor_ > 0) flush_and_wait();
            uint64_t new_cap = std::max<uint64_t>(aligned, std::max<uint64_t>(staging_up_.bytes * 2, 32ull * 1024 * 1024));
            alloc_buf(staging_up_, new_cap, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            up_cursor_ = 0;
        }
        uint64_t off = up_cursor_;
        up_cursor_ += aligned;
        std::memcpy(staging_up_.mapped + off, data, (size_t)bytes);

        D3D12_RESOURCE_BARRIER b0 = {};
        b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b0.Transition = {dst.res.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST};
        cmd_->ResourceBarrier(1, &b0);
        cmd_->CopyBufferRegion(dst.res.Get(), 0, staging_up_.res.Get(), off, bytes);
        b0.Transition = {dst.res.Get(), 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        cmd_->ResourceBarrier(1, &b0);
    }

    // Queue GPU->Readback copy + submit async (returns fence value to wait on while GPU keeps working!)
    uint64_t kickoff_readback(GpuBuf& src, uint64_t bytes) {
        alloc_buf(staging_rb_, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_RESOURCE_BARRIER b0 = {};
        b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b0.Transition = {src.res.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
        cmd_->ResourceBarrier(1, &b0);
        cmd_->CopyBufferRegion(staging_rb_.res.Get(), 0, src.res.Get(), 0, bytes);
        b0.Transition = {src.res.Get(), 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        cmd_->ResourceBarrier(1, &b0);
        return submit_async();
    }

    void readback_from_gpu(GpuBuf& src, void* out_data, uint64_t bytes) {
        uint64_t f = kickoff_readback(src, bytes);
        wait_for_fence(f);
        std::memcpy(out_data, staging_rb_.mapped, (size_t)bytes);
        retired_.clear();
        up_cursor_ = 0;
    }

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
        std::memcpy(out1, staging_rb_.mapped, (size_t)bytes1);
        std::memcpy(out2, staging_rb_.mapped + off2, (size_t)bytes2);
    }

    void dispatch_zero(GpuBuf& dst, uint64_t bytes) {
        uint32_t num_u4 = (uint32_t)((bytes + 15ull) / 16ull);
        uint32_t p[12] = {num_u4};
        cmd_->SetPipelineState(pso_zero_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 12, p, 0);
        cmd_->SetComputeRootUnorderedAccessView(10, dst.va);
        cmd_->Dispatch((num_u4 + 255u) / 256u, 1, 1);
        uav_barrier();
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
            dst.N = (uint32_t)src.N; dst.K = (uint32_t)src.K;
            pqls.push_back({&dst,
                push_bytes(src.w_raw,  (size_t)src.N * src.K),
                push_bytes(src.scale,  (size_t)src.N * sizeof(float)),
                push_bytes(src.wsum_s, (size_t)src.N * sizeof(float)),
                push_bytes(src.bias,   (size_t)src.N * sizeof(float))});
        };
        auto stage_pconv = [&](const PConvRBWeights& src, GpuPConvRB& dst) {
            dst.C = (uint32_t)src.C; dst.N1 = (uint32_t)src.N1;
            stage_ql(src.pconv, dst.pconv); stage_ql(src.c1, dst.c1); stage_ql(src.c2, dst.c2);
        };
        auto stage_dw = [&](const DWConvRBWeights& src, GpuDWConvRB& dst) {
            dst.C = (uint32_t)src.C;
            pdws.push_back({&dst,
                push_bytes(src.dw_w, (size_t)9 * src.C * sizeof(float)),
                push_bytes(src.dw_b, (size_t)src.C * sizeof(float))});
            stage_ql(src.c1, dst.c1); stage_ql(src.c2, dst.c2);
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

        uint64_t off_scale_tbl = push_bytes(m_.scale_lookup.table, 64 * sizeof(float));

        if (!alloc_buf(weight_buf_, blob.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)) {
            err = "Failed to allocate GPU weight buffer"; return false;
        }
        GpuBuf up;
        if (!alloc_buf(up, blob.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)) {
            err = "Failed to allocate GPU weight upload buffer"; return false;
        }
        std::memcpy(up.mapped, blob.data(), blob.size());
        up.res->Unmap(0, nullptr); up.mapped = nullptr;

        cmd_->CopyBufferRegion(weight_buf_.res.Get(), 0, up.res.Get(), 0, blob.size());
        D3D12_RESOURCE_BARRIER tr = {};
        tr.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        tr.Transition = {weight_buf_.res.Get(), 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
        cmd_->ResourceBarrier(1, &tr);
        flush_and_wait();

        D3D12_GPU_VIRTUAL_ADDRESS base = weight_buf_.va;
        for (auto& pq : pqls) {
            pq.dst->w_va = base + pq.w; pq.dst->s_va = base + pq.s;
            pq.dst->ws_va = base + pq.ws; pq.dst->b_va = base + pq.b;
        }
        for (auto& pd : pdws) {
            pd.dst->dw_w_va = base + pd.dw_w; pd.dst->dw_b_va = base + pd.dw_b;
        }
        ga_c0_w_va_ = base + off_ga_c0_w; ga_c0_b_va_ = base + off_ga_c0_b;
        gs_cl_w_va_ = base + off_gs_cl_w; gs_cl_b_va_ = base + off_gs_cl_b;
        scale_tbl_va_ = base + off_scale_tbl;
        for (int i = 0; i < 10; ++i) adapt_va_[i] = base + off_adapt[i];
        return true;
    }

    // ---- Kernel Dispatch Primitives ----

    void dispatch_quant_act(D3D12_GPU_VIRTUAL_ADDRESS x_va, uint32_t M, uint32_t K_in, uint32_t K_pad, bool is_fp16 = false) {
        ensure_gpu_buf(q_i8_buf_, (uint64_t)M * K_pad);
        ensure_gpu_buf(q_sc_buf_, (uint64_t)M * 4u);
        ensure_gpu_buf(q_mn_buf_, (uint64_t)M * 4u);
        uint32_t qp[12] = {M, K_in, K_pad / 4u, is_fp16 ? 1u : 0u};
        cmd_->SetPipelineState((K_in <= 512u) ? pso_q64_.Get() : pso_q256_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 12, qp, 0);
        cmd_->SetComputeRootShaderResourceView(1, x_va);
        cmd_->SetComputeRootUnorderedAccessView(10, q_i8_buf_.va);
        cmd_->SetComputeRootUnorderedAccessView(11, q_sc_buf_.va);
        cmd_->SetComputeRootUnorderedAccessView(12, q_mn_buf_.va);
        cmd_->Dispatch(M, 1, 1);
        uav_barrier();
    }

    void dispatch_gemm_prequant(uint32_t M, const GpuQLinear& W, D3D12_GPU_VIRTUAL_ADDRESS out_va,
                                uint32_t flags = 0, D3D12_GPU_VIRTUAL_ADDRESS res_va = 0,
                                D3D12_GPU_VIRTUAL_ADDRESS adp_va = 0,
                                uint32_t out_stride = 0, uint32_t out_offset = 0) {
        uint32_t gp[12] = {M, W.N, W.K / 4u, flags, out_stride, out_offset};
        // Smart hardware-aware tile selection: 128x128 halves DRAM traffic on both dGPUs and DDR/LPDDR iGPUs
        // (verified +6.3% faster on Intel Arc 140V iGPU!), falling back to 64x64 on narrow N<=96 or tiny grids.
        uint32_t g128 = ((W.N + 127u) / 128u) * ((M + 127u) / 128u);
        bool use_64 = (force_tile_ == 64) ? true :
                      (force_tile_ == 128) ? false :
                      ((W.N <= 96u) || (g128 < (is_uma_ ? 32u : 96u)));
        cmd_->SetPipelineState(use_64 ? pso_gemm64_.Get() : pso_gemm128_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 12, gp, 0);
        cmd_->SetComputeRootShaderResourceView(1, q_i8_buf_.va);
        cmd_->SetComputeRootShaderResourceView(2, W.w_va);
        cmd_->SetComputeRootShaderResourceView(3, q_sc_buf_.va);
        cmd_->SetComputeRootShaderResourceView(4, q_mn_buf_.va);
        cmd_->SetComputeRootShaderResourceView(5, W.s_va);
        cmd_->SetComputeRootShaderResourceView(6, W.ws_va);
        cmd_->SetComputeRootShaderResourceView(7, W.b_va);
        cmd_->SetComputeRootShaderResourceView(8, res_va ? res_va : W.b_va);
        cmd_->SetComputeRootShaderResourceView(9, adp_va ? adp_va : W.b_va);
        cmd_->SetComputeRootUnorderedAccessView(10, out_va);
        if (use_64) cmd_->Dispatch((W.N + 63u) / 64u, (M + 63u) / 64u, 1);
        else        cmd_->Dispatch((W.N + 127u) / 128u, (M + 127u) / 128u, 1);
        uav_barrier();
    }

    void dispatch_qlinear(D3D12_GPU_VIRTUAL_ADDRESS x_va, uint32_t M, const GpuQLinear& W,
                          D3D12_GPU_VIRTUAL_ADDRESS out_va, uint32_t flags = 0,
                          D3D12_GPU_VIRTUAL_ADDRESS res_va = 0, D3D12_GPU_VIRTUAL_ADDRESS adp_va = 0,
                          bool in_fp16 = false) {
        dispatch_quant_act(x_va, M, W.K, W.K, in_fp16);
        dispatch_gemm_prequant(M, W, out_va, flags, res_va, adp_va);
    }

    void dispatch_conv2x2_down(D3D12_GPU_VIRTUAL_ADDRESS in_va, uint32_t H, uint32_t W, uint32_t Cin,
                               const GpuQLinear& Wq, D3D12_GPU_VIRTUAL_ADDRESS out_va,
                               bool in_fp16, bool out_fp16) {
        uint32_t M = (H / 2u) * (W / 2u);
        ensure_gpu_buf(q_i8_buf_, (uint64_t)M * Wq.K);
        ensure_gpu_buf(q_sc_buf_, (uint64_t)M * 4u);
        ensure_gpu_buf(q_mn_buf_, (uint64_t)M * 4u);
        uint32_t p[12] = {H, W, Cin, in_fp16 ? 1u : 0u};
        cmd_->SetPipelineState(pso_pack2q_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 12, p, 0);
        cmd_->SetComputeRootShaderResourceView(1, in_va);
        cmd_->SetComputeRootUnorderedAccessView(10, q_i8_buf_.va);
        cmd_->SetComputeRootUnorderedAccessView(11, q_sc_buf_.va);
        cmd_->SetComputeRootUnorderedAccessView(12, q_mn_buf_.va);
        cmd_->Dispatch(M, 1, 1);
        uav_barrier();
        dispatch_gemm_prequant(M, Wq, out_va, out_fp16 ? 8u : 0u);
    }

    void dispatch_deconv2x2_up(D3D12_GPU_VIRTUAL_ADDRESS in_va, uint32_t H, uint32_t W, uint32_t Cout,
                               const GpuQLinear& Wq, D3D12_GPU_VIRTUAL_ADDRESS out_va,
                               bool in_fp16, bool out_fp16) {
        uint32_t M = H * W;
        uint64_t elem_sz = out_fp16 ? 2ull : 4ull;
        ensure_gpu_buf(pack_buf_, (uint64_t)M * 4u * Cout * elem_sz);
        dispatch_qlinear(in_va, M, Wq, pack_buf_.va, out_fp16 ? 8u : 0u, 0, 0, in_fp16);
        uint32_t total = M * 4u * (Cout / 4u);
        uint32_t p[12] = {H, W, Cout, out_fp16 ? 1u : 0u};
        cmd_->SetPipelineState(pso_unpack2_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 12, p, 0);
        cmd_->SetComputeRootShaderResourceView(1, pack_buf_.va);
        cmd_->SetComputeRootUnorderedAccessView(10, out_va);
        cmd_->Dispatch((total + 255u) / 256u, 1, 1);
        uav_barrier();
    }

    // Zero-im2col, zero-copy-x PConvRB (supports FP16 for g_a/g_s and FP32 for h_a/h_s!)
    bool dispatch_pconv_rb(GpuBuf& x_buf, uint32_t H, uint32_t W, const GpuPConvRB& rb, bool fp16,
                           bool check_cancel = false, bool flush_chunks = false) {
        uint32_t C = rb.C, N1 = rb.N1, M = H * W;
        uint64_t esz = fp16 ? 2ull : 4ull;
        uint32_t f16_flag = fp16 ? 8u : 0u;
        if (!ensure_gpu_buf(tmp_n1_buf_, (uint64_t)M * N1 * esz)) return false;

        uint32_t max_chunk = is_uma_ ? 32768u : 65536u;
        uint32_t strip_rows = std::max(1u, std::min(H, max_chunk / std::max(1u, W)));
        // Ensure (strip_rows * W * N1 * esz) is 256-byte aligned for root UAV offset!
        while (strip_rows > 1u && ((uint64_t)strip_rows * W * N1 * esz) % 256ull != 0ull) --strip_rows;

        int chunk_cnt = 0;
        for (uint32_t y0 = 0; y0 < H; y0 += strip_rows) {
            if (check_cancel && is_cancelled()) return false;
            uint32_t rows = std::min(strip_rows, H - y0);
            uint32_t ms = rows * W;
            if (!ensure_gpu_buf(q_i8_buf_, (uint64_t)ms * rb.pconv.K) ||
                !ensure_gpu_buf(q_sc_buf_, (uint64_t)ms * 4u) ||
                !ensure_gpu_buf(q_mn_buf_, (uint64_t)ms * 4u)) return false;

            uint32_t p[12] = {H, W, C, N1, rb.pconv.K / 4u, y0, rows, fp16 ? 1u : 0u};
            cmd_->SetPipelineState(pso_im2colq_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, p, 0);
            cmd_->SetComputeRootShaderResourceView(1, x_buf.va);
            cmd_->SetComputeRootUnorderedAccessView(10, q_i8_buf_.va);
            cmd_->SetComputeRootUnorderedAccessView(11, q_sc_buf_.va);
            cmd_->SetComputeRootUnorderedAccessView(12, q_mn_buf_.va);
            cmd_->Dispatch(ms, 1, 1);
            uav_barrier();

            uint64_t dst_off = (uint64_t)y0 * W * N1 * esz;
            dispatch_gemm_prequant(ms, rb.pconv, tmp_n1_buf_.va + dst_off, f16_flag);
            if (flush_chunks && ((++chunk_cnt & 15) == 0)) flush_and_wait();
        }

        uint32_t chunk_m = std::min(M, max_chunk);
        while (chunk_m > 16u && ((uint64_t)chunk_m * C * esz) % 256ull != 0ull) chunk_m -= 16u;
        if (!ensure_gpu_buf(tmp2_buf_, (uint64_t)chunk_m * rb.c1.N * esz)) return false;
        chunk_cnt = 0;
        for (uint32_t m0 = 0; m0 < M; m0 += chunk_m) {
            if (check_cancel && is_cancelled()) return false;
            uint32_t cm = std::min(chunk_m, M - m0);
            if (!ensure_gpu_buf(q_i8_buf_, (uint64_t)cm * C) ||
                !ensure_gpu_buf(q_sc_buf_, (uint64_t)cm * 4u) ||
                !ensure_gpu_buf(q_mn_buf_, (uint64_t)cm * 4u)) return false;

            uint32_t mp[12] = {cm, C, N1, fp16 ? 1u : 0u, m0 * N1, m0 * C};
            cmd_->SetPipelineState(pso_mergeq_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, mp, 0);
            cmd_->SetComputeRootShaderResourceView(1, tmp_n1_buf_.va);
            cmd_->SetComputeRootShaderResourceView(2, x_buf.va);
            cmd_->SetComputeRootUnorderedAccessView(10, q_i8_buf_.va);
            cmd_->SetComputeRootUnorderedAccessView(11, q_sc_buf_.va);
            cmd_->SetComputeRootUnorderedAccessView(12, q_mn_buf_.va);
            cmd_->Dispatch(cm, 1, 1);
            uav_barrier();

            uint64_t x_off = (uint64_t)m0 * C * esz;
            dispatch_gemm_prequant(cm, rb.c1, tmp2_buf_.va, 1u | f16_flag);
            dispatch_qlinear(tmp2_buf_.va, cm, rb.c2, x_buf.va + x_off, 2u | f16_flag, x_buf.va + x_off, 0, fp16);
            if (flush_chunks && ((++chunk_cnt & 15) == 0)) flush_and_wait();
        }
        return true;
    }

    // Fused DWConv3x3(960)+quant_act + fused (+Res)*Adapt epilogue (ZERO tmp1, ZERO mul_channel!)
    void dispatch_dwconv_rb(GpuBuf& x_buf, uint32_t H, uint32_t W, const GpuDWConvRB& rb, D3D12_GPU_VIRTUAL_ADDRESS post_mul_va = 0) {
        uint32_t M = H * W;
        ensure_gpu_buf(q_i8_buf_, (uint64_t)M * 960u);
        ensure_gpu_buf(q_sc_buf_, (uint64_t)M * 4u);
        ensure_gpu_buf(q_mn_buf_, (uint64_t)M * 4u);
        ensure_gpu_buf(tmp2_buf_, (uint64_t)M * rb.c1.N * 4u);

        uint32_t dp[12] = {H, W};
        cmd_->SetPipelineState(pso_dw960q_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 12, dp, 0);
        cmd_->SetComputeRootShaderResourceView(1, x_buf.va);
        cmd_->SetComputeRootShaderResourceView(2, rb.dw_w_va);
        cmd_->SetComputeRootShaderResourceView(3, rb.dw_b_va);
        cmd_->SetComputeRootUnorderedAccessView(10, q_i8_buf_.va);
        cmd_->SetComputeRootUnorderedAccessView(11, q_sc_buf_.va);
        cmd_->SetComputeRootUnorderedAccessView(12, q_mn_buf_.va);
        cmd_->Dispatch((W + 7u) / 8u, H, 1);
        uav_barrier();

        dispatch_gemm_prequant(M, rb.c1, tmp2_buf_.va, 1u);
        uint32_t flags = post_mul_va ? (2u | 4u) : 2u;
        dispatch_qlinear(tmp2_buf_.va, M, rb.c2, x_buf.va, flags, x_buf.va, post_mul_va, false);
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

    void dispatch_adaptor(GpuBuf& ctx640, GpuBuf& yhat320, uint32_t M, const GpuQLinear& adp, GpuBuf& out960) {
        ensure_gpu_buf(q_i8_buf_, (uint64_t)M * 960u);
        ensure_gpu_buf(q_sc_buf_, (uint64_t)M * 4u);
        ensure_gpu_buf(q_mn_buf_, (uint64_t)M * 4u);
        uint32_t p[12] = {M};
        cmd_->SetPipelineState(pso_cat960q_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 12, p, 0);
        cmd_->SetComputeRootShaderResourceView(1, ctx640.va);
        cmd_->SetComputeRootShaderResourceView(2, yhat320.va);
        cmd_->SetComputeRootUnorderedAccessView(10, q_i8_buf_.va);
        cmd_->SetComputeRootUnorderedAccessView(11, q_sc_buf_.va);
        cmd_->SetComputeRootUnorderedAccessView(12, q_mn_buf_.va);
        cmd_->Dispatch(M, 1, 1);
        uav_barrier();
        dispatch_gemm_prequant(M, adp, out960.va);
    }

    void dispatch_cross_attn(GpuBuf& x_t, GpuBuf& h_prev, uint32_t H, uint32_t W,
                             const GpuCrossAttn& a, GpuBuf& h_out) {
        uint32_t M = H * W;
        uint64_t bytes = (uint64_t)M * a.C * 4u;
        // Alias Q/K/V inside tmp2_buf_ (3 * M * 640 * 4) and O inside buf_a_ (M * 960 * 4) — saves 2 GB VRAM on 48 MP!
        ensure_gpu_buf(tmp2_buf_, bytes * 3ull);
        ensure_gpu_buf(buf_a_, bytes);
        D3D12_GPU_VIRTUAL_ADDRESS va_q = tmp2_buf_.va;
        D3D12_GPU_VIRTUAL_ADDRESS va_k = tmp2_buf_.va + bytes;
        D3D12_GPU_VIRTUAL_ADDRESS va_v = tmp2_buf_.va + bytes * 2ull;
        D3D12_GPU_VIRTUAL_ADDRESS va_o = buf_a_.va;

        // Reuse quantized x_t for q & o, and quantized h_prev for k & v!
        dispatch_quant_act(x_t.va, M, a.C, a.q.K, false);
        dispatch_gemm_prequant(M, a.q, va_q);
        dispatch_gemm_prequant(M, a.o, va_o);

        dispatch_quant_act(h_prev.va, M, a.C, a.k.K, false);
        dispatch_gemm_prequant(M, a.k, va_k);
        dispatch_gemm_prequant(M, a.v, va_v);

        float inv_sqrt = 1.0f / std::sqrt(20.0f);
        uint32_t inv_bits = 0; std::memcpy(&inv_bits, &inv_sqrt, 4);
        uint32_t ap[12] = {H, W, a.C, a.ws, a.heads, inv_bits};
        uint32_t groups = (H / a.ws) * (W / a.ws) * a.heads;
        cmd_->SetPipelineState(pso_attn_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 12, ap, 0);
        cmd_->SetComputeRootShaderResourceView(1, va_q);
        cmd_->SetComputeRootShaderResourceView(2, va_k);
        cmd_->SetComputeRootShaderResourceView(3, va_v);
        cmd_->SetComputeRootShaderResourceView(4, va_o);
        cmd_->SetComputeRootUnorderedAccessView(10, h_out.va);
        cmd_->Dispatch(groups, 1, 1);
        uav_barrier();
    }

    // ---- Subnetworks on GPU ----

    bool gpu_g_a(const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t stride, uint32_t Hp, uint32_t Wp, std::string& err) {
        const bool prog = has_progress_cb();
        const bool huge = ((uint64_t)Hp * Wp >= 10000000ull);
        auto stage_sync = [&](int32_t pm, int32_t cap, const char* lbl) -> bool {
            if (prog || huge) flush_and_wait();
            if (prog && !report_progress(pm, cap, lbl)) { err = "Cancelled by user"; return false; }
            return true;
        };

        uint32_t pad_l = (Wp - w) / 2u, pad_t = (Hp - h) / 2u;
        uint64_t rgb_bytes = (uint64_t)h * stride;
        if (!ensure_gpu_buf(rgb_in_buf_, rgb_bytes)) { err = "GPU out of memory for input buffer"; return false; }
        upload_to_gpu(rgb_in_buf_, rgb, rgb_bytes);

        uint32_t h1 = Hp / 2u, w1 = Wp / 2u;
        if (!ensure_gpu_buf(buf_b_, (uint64_t)h1 * w1 * 96u * 2u)) { err = "GPU out of memory in g_a stage 1"; return false; }
        {
            uint32_t p[12] = {w, h, stride, Wp, Hp, pad_l, pad_t};
            cmd_->SetPipelineState(pso_conv4_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, p, 0);
            cmd_->SetComputeRootShaderResourceView(1, rgb_in_buf_.va);
            cmd_->SetComputeRootShaderResourceView(2, ga_c0_w_va_);
            cmd_->SetComputeRootShaderResourceView(3, ga_c0_b_va_);
            cmd_->SetComputeRootUnorderedAccessView(10, buf_b_.va);
            cmd_->Dispatch((w1 + 3u) / 4u, h1, 1);
            uav_barrier();
        }
        if (!dispatch_pconv_rb(buf_b_, h1, w1, ga_rb0_, true, prog, huge)) {
            flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_a rb0"; return false;
        }
        if (huge && !stage_sync(70, 135, "Analyzing image (1 of 4)...")) return false;
        if (!dispatch_pconv_rb(buf_b_, h1, w1, ga_rb1_, true, prog, huge)) {
            flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_a rb1"; return false;
        }
        if (!stage_sync(135, 240, "Analyzing image (2 of 4)...")) return false;

        uint32_t h2 = h1 / 2u, w2 = w1 / 2u;
        if (!ensure_gpu_buf(buf_a_, (uint64_t)h2 * w2 * 192u * 2u)) { err = "GPU out of memory in g_a stage 2"; return false; }
        dispatch_conv2x2_down(buf_b_.va, h1, w1, 96u, ga_d1_, buf_a_.va, true, true);
        if (!dispatch_pconv_rb(buf_a_, h2, w2, ga_rb2_, true, prog, huge) ||
            !dispatch_pconv_rb(buf_a_, h2, w2, ga_rb3_, true, prog, huge)) {
            flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_a stage 2"; return false;
        }
        if (!stage_sync(240, 295, "Analyzing image (3 of 4)...")) return false;

        uint32_t h3 = h2 / 2u, w3 = w2 / 2u;
        if (!ensure_gpu_buf(buf_b_, (uint64_t)h3 * w3 * 384u * 2u)) { err = "GPU out of memory in g_a stage 3"; return false; }
        dispatch_conv2x2_down(buf_a_.va, h2, w2, 192u, ga_d2_, buf_b_.va, true, true);
        for (size_t k = 0; k < ga_rbm_.size(); ++k) {
            if (!dispatch_pconv_rb(buf_b_, h3, w3, ga_rbm_[k], true, prog, huge)) {
                flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_a stage 3"; return false;
            }
            if (k == 1 && !stage_sync(295, 350, "Analyzing image (4 of 4)...")) return false;
        }

        uint32_t h4 = h3 / 2u, w4 = w3 / 2u;
        if (!ensure_gpu_buf(y_gpu_, (uint64_t)h4 * w4 * 320u * 4u)) { err = "GPU out of memory for latent buffer"; return false; }
        dispatch_conv2x2_down(buf_b_.va, h3, w3, 384u, ga_d3_, y_gpu_.va, true, false);
        return true;
    }

    void gpu_h_a(uint32_t Hy, uint32_t Wy, std::vector<float>& z_cpu) {
        uint64_t y_bytes = (uint64_t)Hy * Wy * 320u * 4u;
        ensure_gpu_buf(buf_a_, y_bytes);
        D3D12_RESOURCE_BARRIER bs[2] = {};
        bs[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bs[0].Transition = {y_gpu_.res.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
        bs[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bs[1].Transition = {buf_a_.res.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST};
        cmd_->ResourceBarrier(2, bs);
        cmd_->CopyBufferRegion(buf_a_.res.Get(), 0, y_gpu_.res.Get(), 0, y_bytes);
        bs[0].Transition = {y_gpu_.res.Get(), 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        bs[1].Transition = {buf_a_.res.Get(), 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        cmd_->ResourceBarrier(2, bs);

        dispatch_pconv_rb(buf_a_, Hy, Wy, ha_rb0_, false);
        uint32_t h1 = Hy / 2u, w1 = Wy / 2u;
        ensure_gpu_buf(buf_b_, (uint64_t)h1 * w1 * 256u * 4u);
        dispatch_conv2x2_down(buf_a_.va, Hy, Wy, 320u, ha_d1_, buf_b_.va, false, false);
        dispatch_pconv_rb(buf_b_, h1, w1, ha_rb1_, false);
        dispatch_pconv_rb(buf_b_, h1, w1, ha_rb2_, false);
        dispatch_pconv_rb(buf_b_, h1, w1, ha_rb3_, false);

        uint32_t h2 = h1 / 2u, w2 = w1 / 2u;
        ensure_gpu_buf(buf_a_, (uint64_t)h2 * w2 * 256u * 4u);
        dispatch_conv2x2_down(buf_b_.va, h1, w1, 256u, ha_d2_, buf_a_.va, false, false);

        z_cpu.resize((size_t)h2 * w2 * 256u);
        readback_from_gpu(buf_a_, z_cpu.data(), (uint64_t)z_cpu.size() * 4u);
    }

    void gpu_h_s(const std::vector<float>& z_hat, uint32_t Hz, uint32_t Wz) {
        ensure_gpu_buf(buf_a_, (uint64_t)Hz * Wz * 256u * 4u);
        upload_to_gpu(buf_a_, z_hat.data(), (uint64_t)z_hat.size() * 4u);

        uint32_t h1 = Hz * 2u, w1 = Wz * 2u;
        ensure_gpu_buf(buf_b_, (uint64_t)h1 * w1 * 256u * 4u);
        dispatch_deconv2x2_up(buf_a_.va, Hz, Wz, 256u, hs_u0_, buf_b_.va, false, false);
        dispatch_pconv_rb(buf_b_, h1, w1, hs_rb0_, false);
        dispatch_pconv_rb(buf_b_, h1, w1, hs_rb1_, false);
        dispatch_pconv_rb(buf_b_, h1, w1, hs_rb2_, false);

        uint32_t h2 = h1 * 2u, w2 = w1 * 2u;
        ensure_gpu_buf(common_g_, (uint64_t)h2 * w2 * 640u * 4u);
        dispatch_deconv2x2_up(buf_b_.va, h1, w1, 640u, hs_u1_, common_g_.va, false, false);
        dispatch_pconv_rb(common_g_, h2, w2, hs_rb3_, false);
    }

    bool gpu_g_s_to_u8(GpuBuf& y_hat_buf, uint32_t Hy, uint32_t Wy,
                       uint32_t orig_w, uint32_t orig_h, bool output_bgra, uint8_t* out_rgba, std::string& err) {
        const bool prog = has_progress_cb();
        const bool huge = ((uint64_t)Hy * 16u * Wy * 16u >= 10000000ull);
        auto stage_sync = [&](int32_t pm, int32_t cap, const char* lbl) -> bool {
            if (prog || huge) flush_and_wait();
            if (prog && !report_progress(pm, cap, lbl)) { err = "Cancelled by user"; return false; }
            return true;
        };

        uint32_t h3 = Hy * 2u, w3 = Wy * 2u;
        if (!ensure_gpu_buf(buf_b_, (uint64_t)h3 * w3 * 384u * 2u)) { err = "GPU out of memory in g_s stage 1"; return false; }
        dispatch_deconv2x2_up(y_hat_buf.va, Hy, Wy, 384u, gs_u0_, buf_b_.va, false, true);
        for (size_t k = 0; k < gs_rbm_.size(); ++k) {
            if (!dispatch_pconv_rb(buf_b_, h3, w3, gs_rbm_[k], true, prog, huge)) {
                flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_s stage 1"; return false;
            }
            if (k == 1 && !stage_sync(705, 755, "Reconstructing image (2 of 4)...")) return false;
        }
        if (!stage_sync(755, 860, "Reconstructing image (3 of 4)...")) return false;

        uint32_t h2 = h3 * 2u, w2 = w3 * 2u;
        if (!ensure_gpu_buf(buf_a_, (uint64_t)h2 * w2 * 192u * 2u)) { err = "GPU out of memory in g_s stage 3"; return false; }
        dispatch_deconv2x2_up(buf_b_.va, h3, w3, 192u, gs_u1_, buf_a_.va, true, true);
        if (!dispatch_pconv_rb(buf_a_, h2, w2, gs_rb0_, true, prog, huge) ||
            !dispatch_pconv_rb(buf_a_, h2, w2, gs_rb1_, true, prog, huge)) {
            flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_s stage 3"; return false;
        }
        if (!stage_sync(860, 980, "Reconstructing image (4 of 4)...")) return false;

        uint32_t h1 = h2 * 2u, w1 = w2 * 2u;
        if (huge) {
            if (buf_b_.res) { buf_b_.res.Reset(); buf_b_.bytes = 0; buf_b_.va = 0; }
            retired_.clear();
        }
        if (!ensure_gpu_buf(buf_b_, (uint64_t)h1 * w1 * 96u * 2u)) { err = "GPU out of memory in g_s stage 4"; return false; }
        dispatch_deconv2x2_up(buf_a_.va, h2, w2, 96u, gs_u2_, buf_b_.va, true, true);
        if (huge) {
            flush_and_wait();
            if (buf_a_.res)    { buf_a_.res.Reset();    buf_a_.bytes = 0;    buf_a_.va = 0; }
            if (pack_buf_.res) { pack_buf_.res.Reset(); pack_buf_.bytes = 0; pack_buf_.va = 0; }
            retired_.clear();
        }
        if (!dispatch_pconv_rb(buf_b_, h1, w1, gs_rb2_, true, prog, huge)) {
            flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_s rb2"; return false;
        }
        if (huge && !stage_sync(920, 980, "Reconstructing image (4 of 4)...")) return false;
        if (!dispatch_pconv_rb(buf_b_, h1, w1, gs_rb3_, true, prog, huge)) {
            flush_and_wait(); err = is_cancelled() ? "Cancelled by user" : "GPU out of memory in g_s rb3"; return false;
        }

        uint32_t Hp = h1 * 2u, Wp = w1 * 2u;
        uint32_t pad_l = (Wp - orig_w) / 2u, pad_t = (Hp - orig_h) / 2u;
        uint64_t out_bytes = (uint64_t)orig_w * orig_h * 4u;
        if (!ensure_gpu_buf(rgba_out_buf_, out_bytes)) { err = "GPU out of memory for output buffer"; return false; }

        uint32_t p[12] = {h1, w1, orig_w, orig_h, pad_l, pad_t, output_bgra ? 1u : 0u};
        cmd_->SetPipelineState(pso_deconv4_.Get());
        cmd_->SetComputeRoot32BitConstants(0, 12, p, 0);
        cmd_->SetComputeRootShaderResourceView(1, buf_b_.va);
        cmd_->SetComputeRootShaderResourceView(2, gs_cl_w_va_);
        cmd_->SetComputeRootShaderResourceView(3, gs_cl_b_va_);
        cmd_->SetComputeRootUnorderedAccessView(10, rgba_out_buf_.va);
        cmd_->Dispatch((Wp + 15u) / 16u, (Hp + 7u) / 8u, 1);
        uav_barrier();

        readback_from_gpu(rgba_out_buf_, out_rgba, out_bytes);
        return true;
    }

    // ---- Top-Level ZERO-STALL Single-Submission D3D12 Encode ----
    bool encode(const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t stride,
                EncodedStreams& out, std::string& err) override {
        StageProfiler prof("D3D12-v2.1-ENCODE");
        cmd_->SetComputeRootSignature(rs_.Get());

        const uint32_t p = 256u;
        uint32_t Hp = (h + p - 1u) / p * p;
        uint32_t Wp = (w + p - 1u) / p * p;
        uint32_t Hy = Hp / 16u, Wy = Wp / 16u;
        uint32_t H2 = Hy / 2u,  W2 = Wy / 2u;
        uint32_t H4 = Hy / 4u,  W4 = Wy / 4u;
        uint32_t Hz = H4,       Wz = W4;

        // 1. g_a & h_a on GPU
        if (!report_progress(1, 135, "Analyzing image (1 of 4)...")) { err = "Cancelled by user"; return false; }
        if (!gpu_g_a(rgb, w, h, stride, Hp, Wp, err)) return false;
        if (prof.on) { flush_and_wait(); prof.mark("g_a"); }

        std::vector<float> z_cpu;
        gpu_h_a(Hy, Wy, z_cpu);
        prof.mark("h_a+rb");
        const bool huge_vram = ((uint64_t)Hp * Wp >= 24000000ull);
        auto release_d3d = [&](GpuBuf& b) {
            if (b.res) { if (b.mapped) { b.res->Unmap(0, nullptr); b.mapped = nullptr; } b.res.Reset(); b.bytes = 0; b.va = 0; }
        };
        if (huge_vram) {
            release_d3d(rgb_in_buf_); release_d3d(tmp_n1_buf_); release_d3d(buf_b_); release_d3d(pack_buf_);
            retired_.clear();
        }
        if (!report_progress(350, 375, "Encoding hyperprior...")) { err = "Cancelled by user"; return false; }

        // 2. rANS encode z
        enc_z_.clear();
        enc_z_.reserve(z_cpu.size());
        for (uint32_t m = 0; m < Hz * Wz; ++m) {
            for (int32_t c = 0; c < 256; ++c) {
                int32_t q = round_even_i32(z_cpu[(size_t)m * 256u + c] - m_.means_hyper[c]);
                enc_z_.encode_symbol(q, c, m_.cdf_z);
                z_cpu[(size_t)m * 256u + c] = (float)q + m_.means_hyper[c];
            }
        }
        out.z_stream = enc_z_.flush(m_.cdf_z);
        out.shape_h = Hz; out.shape_w = Wz; out.pad_h = Hp; out.pad_w = Wp;
        prof.mark("z_rans");

        // 3. h_s(z_hat) on GPU (common_g_ stays on GPU!)
        gpu_h_s(z_cpu, Hz, Wz);
        if (prof.on) { flush_and_wait(); prof.mark("h_s"); }
        if (!report_progress(375, 430, "Encoding coarse context...")) {
            flush_and_wait(); err = "Cancelled by user"; return false;
        }

        // 4. HPCM encode passes
        uint32_t total_syms = Hy * Wy * 320u;
        if (!ensure_gpu_buf(y_s2_g_,     (uint64_t)H2 * W2 * 320u * 4u) ||
            !ensure_gpu_buf(y_s1_g_,     (uint64_t)H4 * W4 * 320u * 4u) ||
            !ensure_gpu_buf(ctx_next_g_, (uint64_t)Hy * Wy * 640u * 4u) ||
            !ensure_gpu_buf(ctx_out_g_,  (uint64_t)Hy * Wy * 640u * 4u) ||
            !ensure_gpu_buf(ctx_new_g_,  (uint64_t)Hy * Wy * 640u * 4u) ||
            !ensure_gpu_buf(yhat_s1_g_,  (uint64_t)H4 * W4 * 320u * 4u) ||
            !ensure_gpu_buf(yhat_s2_g_,  (uint64_t)H2 * W2 * 320u * 4u) ||
            !ensure_gpu_buf(yhat_g_,     (uint64_t)Hy * Wy * 320u * 4u) ||
            !ensure_gpu_buf(buf_a_,      (uint64_t)Hy * Wy * 960u * 4u) ||
            !ensure_gpu_buf(enc_yq_g_,   (uint64_t)total_syms * sizeof(int16_t)) ||
            !ensure_gpu_buf(enc_sidx_g_, (uint64_t)total_syms * sizeof(uint8_t))) {
            flush_and_wait(); err = "GPU out of memory for HPCM context buffers"; return false;
        }

        // Extract CtxS1, Y_s1, Y_s2 on GPU
        {
            uint32_t ep[12] = {Hy, Wy};
            cmd_->SetPipelineState(pso_exts1_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, ep, 0);
            cmd_->SetComputeRootShaderResourceView(1, common_g_.va);
            cmd_->SetComputeRootUnorderedAccessView(10, ctx_next_g_.va);
            cmd_->Dispatch((H4 * W4 * 160u + 255u) / 256u, 1, 1);

            cmd_->SetPipelineState(pso_exty_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, ep, 0);
            cmd_->SetComputeRootShaderResourceView(1, y_gpu_.va);
            cmd_->SetComputeRootUnorderedAccessView(10, y_s2_g_.va);
            cmd_->SetComputeRootUnorderedAccessView(11, y_s1_g_.va);
            cmd_->Dispatch((H2 * W2 * 80u + 255u) / 256u, 1, 1);
            uav_barrier();
            dispatch_zero(yhat_s1_g_, (uint64_t)H4 * W4 * 320u * 4u);
        }

        uint32_t cur_off = 0;
        auto emit_enc_step = [&](D3D12_GPU_VIRTUAL_ADDRESS ctx_va, D3D12_GPU_VIRTUAL_ADDRESS y_va,
                                 D3D12_GPU_VIRTUAL_ADDRESS yh_va, uint32_t H, uint32_t W, uint32_t mode, uint32_t step) {
            uint32_t activeC = (mode == 0u) ? 160u : ((mode == 1u) ? 80u : 40u);
            uint32_t cnt = H * W * activeC;
            uint32_t sp[12] = {H, W, mode, step, cur_off};
            cmd_->SetPipelineState(pso_encstep_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, sp, 0);
            cmd_->SetComputeRootShaderResourceView(1, ctx_va);
            cmd_->SetComputeRootShaderResourceView(2, y_va);
            cmd_->SetComputeRootShaderResourceView(3, scale_tbl_va_);
            cmd_->SetComputeRootUnorderedAccessView(10, yh_va);
            cmd_->SetComputeRootUnorderedAccessView(11, enc_yq_g_.va);
            cmd_->SetComputeRootUnorderedAccessView(12, enc_sidx_g_.va);
            cmd_->Dispatch((cnt / 4u + 255u) / 256u, 1, 1);
            uav_barrier();
            cur_off += cnt;
        };

        // s1 (2 steps)
        emit_enc_step(ctx_next_g_.va, y_s1_g_.va, yhat_s1_g_.va, H4, W4, 0u, 0u);
        dispatch_adaptor(ctx_next_g_, yhat_s1_g_, H4 * W4, adp_s1_[0], buf_a_);
        dispatch_spatial_prior(buf_a_, H4, W4, sp12_b1_, sp12_b2_, sp12_out_, adapt_va_[0], ctx_out_g_);
        dispatch_cross_attn(ctx_out_g_, ctx_next_g_, H4, W4, attn_s1_, ctx_new_g_);
        emit_enc_step(ctx_out_g_.va, y_s1_g_.va, yhat_s1_g_.va, H4, W4, 0u, 1u);

        // s1 -> s2 on GPU
        {
            uint32_t tp[12] = {Hy, Wy};
            cmd_->SetPipelineState(pso_tr12_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, tp, 0);
            cmd_->SetComputeRootShaderResourceView(1, ctx_new_g_.va);
            cmd_->SetComputeRootShaderResourceView(2, yhat_s1_g_.va);
            cmd_->SetComputeRootShaderResourceView(3, common_g_.va);
            cmd_->SetComputeRootUnorderedAccessView(10, ctx_out_g_.va);
            cmd_->SetComputeRootUnorderedAccessView(11, yhat_s2_g_.va);
            cmd_->Dispatch((H2 * W2 * 80u + 255u) / 256u, 1, 1);
            uav_barrier();
            dispatch_qlinear(ctx_out_g_.va, H2 * W2, ctx0_, ctx_next_g_.va);
        }

        // s2 (3 steps)
        for (uint32_t step = 0; step < 3u; ++step) {
            dispatch_adaptor(ctx_next_g_, yhat_s2_g_, H2 * W2, adp_s2_[step], buf_a_);
            dispatch_spatial_prior(buf_a_, H2, W2, sp12_b1_, sp12_b2_, sp12_out_, adapt_va_[step + 1], ctx_out_g_);
            dispatch_cross_attn(ctx_out_g_, ctx_next_g_, H2, W2, attn_s2_, ctx_new_g_);
            std::swap(ctx_next_g_, ctx_new_g_);
            emit_enc_step(ctx_out_g_.va, y_s2_g_.va, yhat_s2_g_.va, H2, W2, 1u, step);
        }

        // s2 -> s3 on GPU
        {
            uint32_t tp[12] = {Hy, Wy};
            cmd_->SetPipelineState(pso_tr23_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, tp, 0);
            cmd_->SetComputeRootShaderResourceView(1, ctx_next_g_.va);
            cmd_->SetComputeRootShaderResourceView(2, yhat_s2_g_.va);
            cmd_->SetComputeRootShaderResourceView(3, common_g_.va);
            cmd_->SetComputeRootUnorderedAccessView(10, ctx_out_g_.va);
            cmd_->SetComputeRootUnorderedAccessView(11, yhat_g_.va);
            cmd_->Dispatch((Hy * Wy * 80u + 255u) / 256u, 1, 1);
            uav_barrier();
            dispatch_qlinear(ctx_out_g_.va, Hy * Wy, ctx1_, ctx_next_g_.va);
        }
        if (prof.on) { flush_and_wait(); prof.mark("s1+s2+trans"); }

        // Pre-allocate flat readback staging buffer for overlapped GPU->CPU rANS during s3!
        uint64_t rb_sidx_base = align256((uint64_t)total_syms * sizeof(int16_t));
        uint64_t rb_total = rb_sidx_base + (uint64_t)total_syms * sizeof(uint8_t);
        if (!alloc_buf(staging_rb_, rb_total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)) {
            flush_and_wait(); err = "Out of memory for readback buffer"; return false;
        }

        auto kickoff_enc_slice = [&](uint32_t slice_off, uint32_t slice_cnt) -> uint64_t {
            D3D12_RESOURCE_BARRIER bs[2] = {};
            bs[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bs[0].Transition = {enc_yq_g_.res.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
            bs[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bs[1].Transition = {enc_sidx_g_.res.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
            cmd_->ResourceBarrier(2, bs);
            cmd_->CopyBufferRegion(staging_rb_.res.Get(), (uint64_t)slice_off * 2u, enc_yq_g_.res.Get(), (uint64_t)slice_off * 2u, (uint64_t)slice_cnt * 2u);
            cmd_->CopyBufferRegion(staging_rb_.res.Get(), rb_sidx_base + (uint64_t)slice_off, enc_sidx_g_.res.Get(), (uint64_t)slice_off, (uint64_t)slice_cnt);
            bs[0].Transition = {enc_yq_g_.res.Get(), 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
            bs[1].Transition = {enc_sidx_g_.res.Get(), 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
            cmd_->ResourceBarrier(2, bs);
            return submit_async();
        };

        auto launch_s3_enc = [&](uint32_t step, uint32_t& out_off, uint32_t& out_cnt) -> uint64_t {
            out_off = cur_off;
            dispatch_adaptor(ctx_next_g_, yhat_g_, Hy * Wy, adp_s3_[step], buf_a_);
            dispatch_spatial_prior(buf_a_, Hy, Wy, sp3_b1_, sp3_b2_, sp3_out_, adapt_va_[step + 4], ctx_out_g_);
            if (prof.on) { flush_and_wait(); prof.mark("s3_sp_gpu"); }
            if (step < 5u) {
                dispatch_cross_attn(ctx_out_g_, ctx_next_g_, Hy, Wy, attn_s3_, ctx_new_g_);
                std::swap(ctx_next_g_, ctx_new_g_);
                if (prof.on) { flush_and_wait(); prof.mark("s3_attn_gpu"); }
            }
            emit_enc_step(ctx_out_g_.va, y_gpu_.va, yhat_g_.va, Hy, Wy, 2u, step);
            out_cnt = cur_off - out_off;
            return kickoff_enc_slice(out_off, out_cnt);
        };

        auto rans_slice = [&](uint32_t off, uint32_t cnt) {
            const int16_t* yq_p = reinterpret_cast<const int16_t*>(staging_rb_.mapped) + off;
            const uint8_t* si_p = staging_rb_.mapped + rb_sidx_base + off;
            for (uint32_t i = 0; i < cnt; ++i) {
                enc_y_.encode_symbol((int32_t)yq_p[i], (int32_t)si_p[i], m_.cdf_y);
            }
        };

        enc_y_.clear();
        enc_y_.reserve(total_syms);
        uint32_t prev_off = 0, prev_cnt = cur_off;
        uint64_t prev_fence = kickoff_enc_slice(prev_off, prev_cnt);

        if (has_progress_cb()) {
            wait_for_fence(prev_fence);
            rans_slice(prev_off, prev_cnt);
            if (!report_progress(430, 525, "Encoding context (1 of 6)...")) {
                retired_.clear(); up_cursor_ = 0;
                err = "Cancelled by user"; return false;
            }
            static constexpr const char* kD3dEncNext[6] = {
                "Encoding context (2 of 6)...", "Encoding context (3 of 6)...",
                "Encoding context (4 of 6)...", "Encoding context (5 of 6)...",
                "Encoding context (6 of 6)...", "Finalizing bitstream..."
            };
            static constexpr int32_t kD3dEncPm[6]  = { 525, 620, 715, 810, 905, 975 };
            static constexpr int32_t kD3dEncCap[6] = { 620, 715, 810, 905, 975, 995 };
            uint32_t s_off = 0, s_cnt = 0;
            uint64_t s_fence = launch_s3_enc(0u, s_off, s_cnt);
            for (uint32_t step = 0; step < 6u; ++step) {
                wait_for_fence(s_fence);
                if (!report_progress(kD3dEncPm[step], kD3dEncCap[step], kD3dEncNext[step])) {
                    retired_.clear(); up_cursor_ = 0;
                    err = "Cancelled by user"; return false;
                }
                uint32_t cur_s_off = s_off, cur_s_cnt = s_cnt;
                if (step + 1u < 6u) s_fence = launch_s3_enc(step + 1u, s_off, s_cnt);
                rans_slice(cur_s_off, cur_s_cnt);
            }
        } else {
            for (uint32_t step = 0; step < 6u; ++step) {
                uint32_t step_off = 0, step_cnt = 0;
                uint64_t cur_fence = launch_s3_enc(step, step_off, step_cnt);
                wait_for_fence(prev_fence);
                rans_slice(prev_off, prev_cnt);
                prev_off = step_off; prev_cnt = step_cnt; prev_fence = cur_fence;
            }
            wait_for_fence(prev_fence);
            rans_slice(prev_off, prev_cnt);
        }

        if (huge_vram) {
            release_d3d(buf_a_); release_d3d(buf_b_); release_d3d(tmp_n1_buf_); release_d3d(tmp2_buf_);
            release_d3d(q_i8_buf_); release_d3d(y_gpu_); release_d3d(yhat_g_); release_d3d(common_g_);
            release_d3d(ctx_next_g_); release_d3d(ctx_out_g_); release_d3d(ctx_new_g_);
            release_d3d(enc_yq_g_); release_d3d(enc_sidx_g_);
        }
        retired_.clear();
        up_cursor_ = 0;
        out.y_stream = enc_y_.flush(m_.cdf_y);
        prof.mark("y_rans_tail+flush");
        prof.dump();
        return true;
    }

    // ---- Top-Level OVERLAPPED D3D12 Decode ----
    bool decode(const uint8_t* z_data, size_t z_len,
                const uint8_t* y_data, size_t y_len,
                uint32_t orig_w, uint32_t orig_h,
                uint32_t shape_w, uint32_t shape_h,
                bool output_bgra,
                std::vector<uint8_t>& out_rgba, std::string& err) override {
        StageProfiler prof("D3D12-v2.1-DECODE");
        cmd_->SetComputeRootSignature(rs_.Get());

        uint32_t Hz = shape_h, Wz = shape_w;
        uint32_t Hy = Hz * 4u, Wy = Wz * 4u;
        uint32_t H2 = Hy / 2u, W2 = Wy / 2u;
        uint32_t H4 = Hz,      W4 = Wz;

        const bool huge_vram = ((uint64_t)Hy * 16u * Wy * 16u >= 24000000ull);
        auto release_d3d = [&](GpuBuf& b) {
            if (b.res) { if (b.mapped) { b.res->Unmap(0, nullptr); b.mapped = nullptr; } b.res.Reset(); b.bytes = 0; b.va = 0; }
        };
        if (huge_vram) {
            release_d3d(buf_b_); release_d3d(tmp_n1_buf_); release_d3d(pack_buf_);
            release_d3d(rgb_in_buf_); release_d3d(rgba_out_buf_);
            retired_.clear();
        }
        // 1. rANS decode z
        if (!report_progress(1, 20, "Decoding hyperprior...")) { err = "Cancelled by user"; return false; }
        dec_z_.set_stream(z_data, z_len);
        std::vector<float> z_hat((size_t)Hz * Wz * 256u);
        for (uint32_t m = 0; m < Hz * Wz; ++m) {
            for (int32_t c = 0; c < 256; ++c) {
                int32_t q = dec_z_.decode_symbol(c, m_.cdf_z);
                z_hat[(size_t)m * 256u + c] = (float)q + m_.means_hyper[c];
            }
        }
        prof.mark("z_rans");

        // 2. h_s(z_hat) on GPU
        gpu_h_s(z_hat, Hz, Wz);
        if (prof.on) { flush_and_wait(); prof.mark("h_s"); }
        if (has_progress_cb()) {
            flush_and_wait();
            if (!report_progress(20, 70, "Decoding coarse context...")) { err = "Cancelled by user"; return false; }
        }

        uint32_t max_step_syms = Hy * Wy * 40u;
        if (!ensure_gpu_buf(ctx_next_g_, (uint64_t)Hy * Wy * 640u * 4u) ||
            !ensure_gpu_buf(ctx_out_g_,  (uint64_t)Hy * Wy * 640u * 4u) ||
            !ensure_gpu_buf(ctx_new_g_,  (uint64_t)Hy * Wy * 640u * 4u) ||
            !ensure_gpu_buf(yhat_s1_g_,  (uint64_t)H4 * W4 * 320u * 4u) ||
            !ensure_gpu_buf(yhat_s2_g_,  (uint64_t)H2 * W2 * 320u * 4u) ||
            !ensure_gpu_buf(yhat_g_,     (uint64_t)Hy * Wy * 320u * 4u) ||
            !ensure_gpu_buf(buf_a_,      (uint64_t)Hy * Wy * 960u * 4u) ||
            !ensure_gpu_buf(dec_sidx_g_, (uint64_t)max_step_syms * sizeof(uint8_t)) ||
            !ensure_gpu_buf(dec_yq_g_,   (uint64_t)max_step_syms * sizeof(int16_t)) ||
            !alloc_buf(staging_rb_, std::max<uint64_t>((uint64_t)orig_w * orig_h * 4u, (uint64_t)max_step_syms),
                       D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)) {
            flush_and_wait(); err = "GPU out of memory for decode buffers"; return false;
        }

        h_yq_.resize(max_step_syms);
        dec_y_.set_stream(y_data, y_len);

        auto kickoff_sidx = [&](D3D12_GPU_VIRTUAL_ADDRESS ctx_va, uint32_t H, uint32_t W, uint32_t mode, uint32_t step, uint32_t& out_cnt) -> uint64_t {
            uint32_t activeC = (mode == 0u) ? 160u : ((mode == 1u) ? 80u : 40u);
            out_cnt = H * W * activeC;
            uint32_t gp[12] = {H, W, mode, step};
            cmd_->SetPipelineState(pso_gathsidx_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, gp, 0);
            cmd_->SetComputeRootShaderResourceView(1, ctx_va);
            cmd_->SetComputeRootShaderResourceView(2, scale_tbl_va_);
            cmd_->SetComputeRootUnorderedAccessView(10, dec_sidx_g_.va);
            cmd_->Dispatch((out_cnt / 4u + 255u) / 256u, 1, 1);
            uav_barrier();
            return kickoff_readback(dec_sidx_g_, out_cnt);
        };

        auto finish_rans_and_scatter = [&](uint64_t f_sidx, uint32_t cnt, D3D12_GPU_VIRTUAL_ADDRESS ctx_va,
                                           D3D12_GPU_VIRTUAL_ADDRESS yh_va, uint32_t H, uint32_t W, uint32_t mode, uint32_t step) {
            wait_for_fence(f_sidx);
            const uint8_t* si = staging_rb_.mapped;
            for (uint32_t i = 0; i < cnt; ++i) {
                h_yq_[i] = (int16_t)dec_y_.decode_symbol((int32_t)si[i], m_.cdf_y);
            }
            upload_to_gpu(dec_yq_g_, h_yq_.data(), (uint64_t)cnt * sizeof(int16_t));
            uint32_t sp[12] = {H, W, mode, step};
            cmd_->SetPipelineState(pso_scatyq_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, sp, 0);
            cmd_->SetComputeRootShaderResourceView(1, dec_yq_g_.va);
            cmd_->SetComputeRootShaderResourceView(2, ctx_va);
            cmd_->SetComputeRootUnorderedAccessView(10, yh_va);
            cmd_->Dispatch((cnt / 4u + 255u) / 256u, 1, 1);
            uav_barrier();
        };

        // --- Scale 1 ---
        {
            uint32_t ep[12] = {Hy, Wy};
            cmd_->SetPipelineState(pso_exts1_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, ep, 0);
            cmd_->SetComputeRootShaderResourceView(1, common_g_.va);
            cmd_->SetComputeRootUnorderedAccessView(10, ctx_next_g_.va);
            cmd_->Dispatch((H4 * W4 * 160u + 255u) / 256u, 1, 1);
            uav_barrier();
            dispatch_zero(yhat_s1_g_, (uint64_t)H4 * W4 * 320u * 4u);
        }
        uint32_t cnt0 = 0;
        uint64_t f0 = kickoff_sidx(ctx_next_g_.va, H4, W4, 0u, 0u, cnt0);
        finish_rans_and_scatter(f0, cnt0, ctx_next_g_.va, yhat_s1_g_.va, H4, W4, 0u, 0u);

        dispatch_adaptor(ctx_next_g_, yhat_s1_g_, H4 * W4, adp_s1_[0], buf_a_);
        dispatch_spatial_prior(buf_a_, H4, W4, sp12_b1_, sp12_b2_, sp12_out_, adapt_va_[0], ctx_out_g_);
        uint32_t cnt1 = 0;
        uint64_t f1 = kickoff_sidx(ctx_out_g_.va, H4, W4, 0u, 1u, cnt1);
        dispatch_cross_attn(ctx_out_g_, ctx_next_g_, H4, W4, attn_s1_, ctx_new_g_);
        submit_async();
        finish_rans_and_scatter(f1, cnt1, ctx_out_g_.va, yhat_s1_g_.va, H4, W4, 0u, 1u);

        // --- s1 -> s2 on GPU ---
        {
            uint32_t tp[12] = {Hy, Wy};
            cmd_->SetPipelineState(pso_tr12_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, tp, 0);
            cmd_->SetComputeRootShaderResourceView(1, ctx_new_g_.va);
            cmd_->SetComputeRootShaderResourceView(2, yhat_s1_g_.va);
            cmd_->SetComputeRootShaderResourceView(3, common_g_.va);
            cmd_->SetComputeRootUnorderedAccessView(10, ctx_out_g_.va);
            cmd_->SetComputeRootUnorderedAccessView(11, yhat_s2_g_.va);
            cmd_->Dispatch((H2 * W2 * 80u + 255u) / 256u, 1, 1);
            uav_barrier();
            dispatch_qlinear(ctx_out_g_.va, H2 * W2, ctx0_, ctx_next_g_.va);
        }

        // --- Scale 2 ---
        for (uint32_t step = 0; step < 3u; ++step) {
            if (is_cancelled()) { flush_and_wait(); err = "Cancelled by user"; return false; }
            dispatch_adaptor(ctx_next_g_, yhat_s2_g_, H2 * W2, adp_s2_[step], buf_a_);
            dispatch_spatial_prior(buf_a_, H2, W2, sp12_b1_, sp12_b2_, sp12_out_, adapt_va_[step + 1], ctx_out_g_);
            uint32_t cnt = 0;
            uint64_t fs = kickoff_sidx(ctx_out_g_.va, H2, W2, 1u, step, cnt);
            dispatch_cross_attn(ctx_out_g_, ctx_next_g_, H2, W2, attn_s2_, ctx_new_g_);
            std::swap(ctx_next_g_, ctx_new_g_);
            submit_async();
            finish_rans_and_scatter(fs, cnt, ctx_out_g_.va, yhat_s2_g_.va, H2, W2, 1u, step);
        }

        // --- s2 -> s3 on GPU ---
        {
            uint32_t tp[12] = {Hy, Wy};
            cmd_->SetPipelineState(pso_tr23_.Get());
            cmd_->SetComputeRoot32BitConstants(0, 12, tp, 0);
            cmd_->SetComputeRootShaderResourceView(1, ctx_next_g_.va);
            cmd_->SetComputeRootShaderResourceView(2, yhat_s2_g_.va);
            cmd_->SetComputeRootShaderResourceView(3, common_g_.va);
            cmd_->SetComputeRootUnorderedAccessView(10, ctx_out_g_.va);
            cmd_->SetComputeRootUnorderedAccessView(11, yhat_g_.va);
            cmd_->Dispatch((Hy * Wy * 80u + 255u) / 256u, 1, 1);
            uav_barrier();
            dispatch_qlinear(ctx_out_g_.va, Hy * Wy, ctx1_, ctx_next_g_.va);
        }
        if (prof.on) { flush_and_wait(); prof.mark("s1+s2+trans"); }

        // --- Scale 3 ---
        if (!report_progress(70, 170, "Decoding context (1 of 6)...")) {
            flush_and_wait(); err = "Cancelled by user"; return false;
        }
        static constexpr const char* kD3dDecSteps[6] = {
            "Decoding context (2 of 6)...", "Decoding context (3 of 6)...",
            "Decoding context (4 of 6)...", "Decoding context (5 of 6)...",
            "Decoding context (6 of 6)...", "Reconstructing image (1 of 4)..."
        };
        static constexpr int32_t kD3dDecPm[6]  = { 170, 270, 370, 470, 570, 650 };
        static constexpr int32_t kD3dDecCap[6] = { 270, 370, 470, 570, 650, 705 };
        for (uint32_t step = 0; step < 6u; ++step) {
            dispatch_adaptor(ctx_next_g_, yhat_g_, Hy * Wy, adp_s3_[step], buf_a_);
            dispatch_spatial_prior(buf_a_, Hy, Wy, sp3_b1_, sp3_b2_, sp3_out_, adapt_va_[step + 4], ctx_out_g_);
            if (prof.on) { flush_and_wait(); prof.mark("s3_sp_gpu"); }

            uint32_t cnt = 0;
            uint64_t fs = kickoff_sidx(ctx_out_g_.va, Hy, Wy, 2u, step, cnt);
            if (step < 5u) {
                dispatch_cross_attn(ctx_out_g_, ctx_next_g_, Hy, Wy, attn_s3_, ctx_new_g_);
                std::swap(ctx_next_g_, ctx_new_g_);
                submit_async();
            }
            finish_rans_and_scatter(fs, cnt, ctx_out_g_.va, yhat_g_.va, Hy, Wy, 2u, step);
            if (prof.on) { flush_and_wait(); prof.mark("s3_attn+rans_ovl"); }
            if (!report_progress(kD3dDecPm[step], kD3dDecCap[step], kD3dDecSteps[step])) {
                flush_and_wait(); err = "Cancelled by user"; return false;
            }
        }

        // 3. g_s + fused deconv4x4_up_u8_f16 -> direct RGBA8/BGRA8 readback!
        if (huge_vram) {
            flush_and_wait();
            release_d3d(common_g_); release_d3d(ctx_next_g_); release_d3d(ctx_out_g_); release_d3d(ctx_new_g_);
            release_d3d(yhat_s1_g_); release_d3d(yhat_s2_g_); release_d3d(tmp2_buf_); release_d3d(q_i8_buf_);
            release_d3d(dec_sidx_g_); release_d3d(dec_yq_g_);
            retired_.clear();
        }
        out_rgba.resize((size_t)orig_w * orig_h * 4u);
        if (!gpu_g_s_to_u8(yhat_g_, Hy, Wy, orig_w, orig_h, output_bgra, out_rgba.data(), err)) return false;
        if (huge_vram) {
            release_d3d(buf_a_); release_d3d(buf_b_); release_d3d(tmp_n1_buf_); release_d3d(pack_buf_);
            release_d3d(yhat_g_); release_d3d(rgba_out_buf_);
            retired_.clear();
        }
        report_progress(980, 995, "Saving decoded image...");
        prof.mark("g_s+u8_rb");
        prof.dump();
        return true;
    }

private:
    const HpcmModel& m_;
    std::string dev_name_;
    bool is_uma_ = false;
    uint32_t vendor_id_ = 0;
    int force_tile_ = 0;

    ComPtr<ID3D12Device> dev_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12CommandAllocator> alloc_[2];
    uint64_t alloc_fence_[2] = {0, 0};
    int cur_alloc_ = 0;
    ComPtr<ID3D12GraphicsCommandList> cmd_;
    ComPtr<ID3D12Fence> fence_;
    HANDLE fence_ev_ = nullptr;
    uint64_t fence_val_ = 0;

    ComPtr<ID3D12RootSignature> rs_;
    ComPtr<ID3D12PipelineState> pso_q64_, pso_q256_, pso_gemm128_, pso_gemm64_;
    ComPtr<ID3D12PipelineState> pso_im2colq_, pso_mergeq_, pso_pack2q_, pso_unpack2_;
    ComPtr<ID3D12PipelineState> pso_cat960q_, pso_dw960q_, pso_conv4_, pso_deconv4_, pso_attn_;
    ComPtr<ID3D12PipelineState> pso_exts1_, pso_exty_, pso_tr12_, pso_tr23_;
    ComPtr<ID3D12PipelineState> pso_encstep_, pso_gathsidx_, pso_scatyq_, pso_zero_;

    // Weights
    GpuBuf weight_buf_;
    D3D12_GPU_VIRTUAL_ADDRESS ga_c0_w_va_ = 0, ga_c0_b_va_ = 0;
    D3D12_GPU_VIRTUAL_ADDRESS gs_cl_w_va_ = 0, gs_cl_b_va_ = 0, scale_tbl_va_ = 0;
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

    // Scratch & staging
    std::vector<ComPtr<ID3D12Resource>> retired_;
    uint64_t up_cursor_ = 0;
    GpuBuf staging_up_, staging_rb_;
    GpuBuf q_i8_buf_, q_sc_buf_, q_mn_buf_;
    GpuBuf pack_buf_, tmp_n1_buf_, tmp2_buf_, rgb_in_buf_, rgba_out_buf_;
    GpuBuf buf_a_, buf_b_, y_gpu_, y_s2_g_, y_s1_g_, common_g_;
    GpuBuf attn_q_, attn_k_, attn_v_, attn_o_;
    GpuBuf ctx_next_g_, ctx_out_g_, ctx_new_g_, yhat_g_, yhat_s1_g_, yhat_s2_g_;
    GpuBuf enc_yq_g_, enc_sidx_g_, dec_sidx_g_, dec_yq_g_;

    std::vector<int16_t> h_yq_;
    std::vector<uint8_t> h_sidx_;
    FastRansEncoder enc_z_, enc_y_;
    FastRansDecoder dec_z_, dec_y_;
};

} // namespace

std::unique_ptr<HpcmBackend> create_gpu_d3d12_backend(const HpcmModel& model, std::string& err) {
    auto b = std::make_unique<HpcmGpuD3D12Backend>(model);
    if (!b->init(err)) return nullptr;
    return b;
}

} // namespace hpcm
