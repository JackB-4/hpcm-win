// Zero-CUDA-Install NVIDIA GPU Engine for LIC-HPCM (CUDA Driver API via nvcuda.dll + Embedded PTX).
// - ZERO CUDA Toolkit installation required (dynamically loads System32\nvcuda.dll at runtime).
// - SM 8.0+ (RTX 30xx/40xx/50xx): INT8 Tensor Cores (mma.sync.m16n8k32 + ldmatrix + cp.async, 100+ TOPS!).
// - SM 6.1+ (GTX 10xx/16xx/RTX 20xx): Universal NVIDIA DP4a fallback.
// - Non-NVIDIA GPUs (AMD/Intel): LoadLibraryA("nvcuda.dll") fails cleanly -> auto-routes to D3D12 SM6.4!
// - 100% BIT-EXACT cross-device bitstream compatibility with hpcm_cpu.cpp & hpcm_gpu_d3d12.cpp!
#define NOMINMAX
#pragma fp_contract(off)

#include "../include/hpcm_engine.h"
#include "../include/hpcm_profile.h"
#include "cuda/hpcm_kernels_ptx.h"

#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace hpcm {

namespace {

// Minimal CUDA Driver API ABI definitions (zero dependency on cuda.h / cuda.lib!)
using CUresult    = int;
using CUdevice    = int;
using CUdeviceptr = uint64_t;
using CUcontext   = void*;
using CUmodule    = void*;
using CUfunction  = void*;
using CUstream    = void*;
using CUevent     = void*;

static constexpr CUresult CUDA_SUCCESS = 0;
static constexpr unsigned int CU_STREAM_NON_BLOCKING = 0x1;
static constexpr unsigned int CU_EVENT_DISABLE_TIMING = 0x2;
static constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
static constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

struct CudaDriverApi {
    HMODULE dll = nullptr;

    CUresult (WINAPI *cuInit)(unsigned int) = nullptr;
    CUresult (WINAPI *cuDeviceGetCount)(int*) = nullptr;
    CUresult (WINAPI *cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (WINAPI *cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (WINAPI *cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (WINAPI *cuCtxCreate)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (WINAPI *cuCtxDestroy)(CUcontext) = nullptr;
    CUresult (WINAPI *cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (WINAPI *cuCtxSynchronize)(void) = nullptr;
    CUresult (WINAPI *cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (WINAPI *cuModuleUnload)(CUmodule) = nullptr;
    CUresult (WINAPI *cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (WINAPI *cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (WINAPI *cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (WINAPI *cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    CUresult (WINAPI *cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
    CUresult (WINAPI *cuMemFreeHost)(void*) = nullptr;
    CUresult (WINAPI *cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (WINAPI *cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (WINAPI *cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (WINAPI *cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (WINAPI *cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (WINAPI *cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (WINAPI *cuStreamDestroy)(CUstream) = nullptr;
    CUresult (WINAPI *cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (WINAPI *cuStreamWaitEvent)(CUstream, CUevent, unsigned int) = nullptr;
    CUresult (WINAPI *cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (WINAPI *cuEventDestroy)(CUevent) = nullptr;
    CUresult (WINAPI *cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (WINAPI *cuEventSynchronize)(CUevent) = nullptr;
    CUresult (WINAPI *cuLaunchKernel)(
        CUfunction, unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**) = nullptr;

    bool load() {
        dll = LoadLibraryA("nvcuda.dll");
        if (!dll) return false;
        auto get = [&](auto& fn, const char* name) -> bool {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(GetProcAddress(dll, name));
            return fn != nullptr;
        };
        return get(cuInit, "cuInit") &&
               get(cuDeviceGetCount, "cuDeviceGetCount") &&
               get(cuDeviceGet, "cuDeviceGet") &&
               get(cuDeviceGetName, "cuDeviceGetName") &&
               get(cuDeviceGetAttribute, "cuDeviceGetAttribute") &&
               get(cuCtxCreate, "cuCtxCreate_v2") &&
               get(cuCtxDestroy, "cuCtxDestroy_v2") &&
               get(cuCtxSetCurrent, "cuCtxSetCurrent") &&
               get(cuCtxSynchronize, "cuCtxSynchronize") &&
               get(cuModuleLoadData, "cuModuleLoadData") &&
               get(cuModuleUnload, "cuModuleUnload") &&
               get(cuModuleGetFunction, "cuModuleGetFunction") &&
               get(cuMemAlloc, "cuMemAlloc_v2") &&
               get(cuMemFree, "cuMemFree_v2") &&
               get(cuMemsetD8Async, "cuMemsetD8Async") &&
               get(cuMemHostAlloc, "cuMemHostAlloc") &&
               get(cuMemFreeHost, "cuMemFreeHost") &&
               get(cuMemcpyHtoD, "cuMemcpyHtoD_v2") &&
               get(cuMemcpyDtoH, "cuMemcpyDtoH_v2") &&
               get(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2") &&
               get(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2") &&
               get(cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2") &&
               get(cuStreamCreate, "cuStreamCreate") &&
               get(cuStreamDestroy, "cuStreamDestroy_v2") &&
               get(cuStreamSynchronize, "cuStreamSynchronize") &&
               get(cuStreamWaitEvent, "cuStreamWaitEvent") &&
               get(cuEventCreate, "cuEventCreate") &&
               get(cuEventDestroy, "cuEventDestroy_v2") &&
               get(cuEventRecord, "cuEventRecord") &&
               get(cuEventSynchronize, "cuEventSynchronize") &&
               get(cuLaunchKernel, "cuLaunchKernel");
    }

    ~CudaDriverApi() {
        if (dll) FreeLibrary(dll);
    }
};

// Decompress embedded XPRESS_HUFF PTX via built-in Windows ntdll.dll (0 external deps!)
static bool decompress_xpress_huff(const uint8_t* comp, size_t comp_sz, size_t raw_sz, std::vector<char>& out) {
    HMODULE ntdll = GetModuleHandleA("ntdll.dll");
    if (!ntdll) return false;
    using RtlGetWsFn = LONG (NTAPI*)(USHORT, PULONG, PULONG);
    using RtlDecompExFn = LONG (NTAPI*)(USHORT, PUCHAR, ULONG, PUCHAR, ULONG, PULONG, PVOID);
    auto pGetWs = reinterpret_cast<RtlGetWsFn>(GetProcAddress(ntdll, "RtlGetCompressionWorkSpaceSize"));
    auto pDecEx = reinterpret_cast<RtlDecompExFn>(GetProcAddress(ntdll, "RtlDecompressBufferEx"));
    if (!pGetWs || !pDecEx) return false;

    const USHORT FMT = 0x0004; // COMPRESSION_FORMAT_XPRESS_HUFF
    ULONG ws_buf = 0, ws_frag = 0;
    if (pGetWs(FMT, &ws_buf, &ws_frag) != 0) return false;
    std::vector<uint8_t> ws(ws_frag);
    out.resize(raw_sz + 1, 0);
    ULONG out_sz = 0;
    LONG rc = pDecEx(FMT, reinterpret_cast<PUCHAR>(out.data()), (ULONG)raw_sz,
                     const_cast<PUCHAR>(comp), (ULONG)comp_sz, &out_sz, ws.data());
    return rc == 0 && out_sz == raw_sz;
}

static inline uint64_t align256(uint64_t v) { return (v + 255ull) & ~255ull; }

static inline int32_t round_even_i32(float x) {
    return _mm_cvtss_si32(_mm_set_ss(x));
}

struct CuBuf {
    CUdeviceptr ptr = 0;
    size_t bytes = 0;
};

struct CuPinned {
    void* ptr = nullptr;
    size_t bytes = 0;
};

struct CuQLinear {
    uint32_t N = 0, K = 0;
    CUdeviceptr w = 0, s = 0, ws = 0, b = 0;
};

struct CuPConvRB {
    uint32_t C = 0, N1 = 0;
    CuQLinear pconv, c1, c2;
};

struct CuDWConvRB {
    uint32_t C = 0;
    CUdeviceptr dw_w = 0, dw_b = 0;
    CuQLinear c1, c2;
};

struct CuCrossAttn {
    uint32_t C = 640, ws = 8, heads = 32;
    CuQLinear q, k, v, o;
};

class HpcmGpuCudaBackend final : public HpcmBackend {
public:
    explicit HpcmGpuCudaBackend(const HpcmModel& model) : m_(model) {}

    ~HpcmGpuCudaBackend() override {
        if (ctx_) {
            cu_.cuCtxSetCurrent(ctx_);
            cu_.cuCtxSynchronize();
            auto free_buf = [&](CuBuf& b) { if (b.ptr) { cu_.cuMemFree(b.ptr); b.ptr = 0; } };
            auto free_pin = [&](CuPinned& p) { if (p.ptr) { cu_.cuMemFreeHost(p.ptr); p.ptr = 0; } };
            free_buf(weight_buf_);
            free_buf(q_i8_); free_buf(q_sc_); free_buf(q_mn_);
            free_buf(tmp_n1_); free_buf(tmp2_); free_buf(pack_buf_);
            free_buf(buf_a_); free_buf(buf_b_); free_buf(rgb_in_); free_buf(rgba_out_);
            free_buf(y_gpu_); free_buf(y_s2_g_); free_buf(y_s1_g_); free_buf(common_g_);
            free_buf(attn_q_); free_buf(attn_k_); free_buf(attn_v_); free_buf(attn_o_);
            free_buf(ctx_next_g_); free_buf(ctx_out_g_); free_buf(ctx_new_g_); free_buf(yhat_g_);
            free_buf(yhat_s1_g_); free_buf(yhat_s2_g_);
            free_buf(enc_yq_g_); free_buf(enc_sidx_g_);
            free_buf(dec_sidx_g_); free_buf(dec_yq_g_);
            free_pin(pin_rgb_); free_pin(pin_rgba_);
            free_pin(pin_z_); free_pin(pin_yq_); free_pin(pin_sidx_);
            for (auto& ev : ev_enc_) if (ev) cu_.cuEventDestroy(ev);
            if (ev_sidx_ready_) cu_.cuEventDestroy(ev_sidx_ready_);
            if (ev_sidx_copied_) cu_.cuEventDestroy(ev_sidx_copied_);
            if (ev_yq_copied_) cu_.cuEventDestroy(ev_yq_copied_);
            if (stream_main_) cu_.cuStreamDestroy(stream_main_);
            if (stream_xfer_) cu_.cuStreamDestroy(stream_xfer_);
            if (mod_common_) cu_.cuModuleUnload(mod_common_);
            if (mod_gemm_) cu_.cuModuleUnload(mod_gemm_);
            cu_.cuCtxDestroy(ctx_);
            ctx_ = nullptr;
        }
    }

    bool init(std::string& err) {
        if (!cu_.load()) {
            err = "nvcuda.dll not available";
            return false;
        }
        if (cu_.cuInit(0) != CUDA_SUCCESS) {
            err = "cuInit failed";
            return false;
        }
        int dev_count = 0;
        if (cu_.cuDeviceGetCount(&dev_count) != CUDA_SUCCESS || dev_count <= 0) {
            err = "No NVIDIA CUDA devices found";
            return false;
        }
        // Pick highest compute capability NVIDIA GPU
        CUdevice best_dev = 0;
        int best_cc = 0;
        for (int i = 0; i < dev_count; ++i) {
            CUdevice d = 0;
            if (cu_.cuDeviceGet(&d, i) != CUDA_SUCCESS) continue;
            int maj = 0, mn = 0;
            cu_.cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d);
            cu_.cuDeviceGetAttribute(&mn,  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d);
            int cc = maj * 10 + mn;
            if (cc > best_cc) { best_cc = cc; best_dev = d; }
        }
        if (best_cc < 61) {
            err = "NVIDIA GPU compute capability < 6.1 (falling back to D3D12)";
            return false;
        }
        if (std::getenv("HPCM_FORCE_SM61") && best_cc >= 80) best_cc = 61;
        if (std::getenv("HPCM_FORCE_TILE_G"))  force_tile_g_ = true;
        if (std::getenv("HPCM_FORCE_GPU_OOM")) force_oom_ = true;
        cc_ = best_cc;
        char name_buf[128] = {};
        cu_.cuDeviceGetName(name_buf, sizeof(name_buf), best_dev);
        dev_name_ = std::string(name_buf) + (cc_ >= 80 ? " (CUDA Tensor Core INT8)" : " (CUDA DP4a INT8)");

        if (cu_.cuCtxCreate(&ctx_, 0, best_dev) != CUDA_SUCCESS) {
            err = "cuCtxCreate failed";
            return false;
        }

        // Decompress and JIT-load embedded PTX modules (cached by NVIDIA driver!)
        std::vector<char> ptx_common, ptx_gemm;
        if (!decompress_xpress_huff(hpcm_ptx::ptx_common_comp, hpcm_ptx::ptx_common_comp_size,
                                    hpcm_ptx::ptx_common_raw_size, ptx_common)) {
            err = "Failed to decompress common PTX";
            return false;
        }
        const uint8_t* g_comp = (cc_ >= 80) ? hpcm_ptx::ptx_gemm_sm80_comp : hpcm_ptx::ptx_gemm_sm61_comp;
        size_t g_csz = (cc_ >= 80) ? hpcm_ptx::ptx_gemm_sm80_comp_size : hpcm_ptx::ptx_gemm_sm61_comp_size;
        size_t g_rsz = (cc_ >= 80) ? hpcm_ptx::ptx_gemm_sm80_raw_size  : hpcm_ptx::ptx_gemm_sm61_raw_size;
        if (!decompress_xpress_huff(g_comp, g_csz, g_rsz, ptx_gemm)) {
            err = "Failed to decompress GEMM PTX";
            return false;
        }

        if (cu_.cuModuleLoadData(&mod_common_, ptx_common.data()) != CUDA_SUCCESS ||
            cu_.cuModuleLoadData(&mod_gemm_,   ptx_gemm.data())   != CUDA_SUCCESS) {
            err = "cuModuleLoadData failed (update NVIDIA driver)";
            return false;
        }

        auto get_fn = [&](CUmodule mod, CUfunction& fn, const char* name) -> bool {
            return cu_.cuModuleGetFunction(&fn, mod, name) == CUDA_SUCCESS;
        };
        if (!get_fn(mod_gemm_,   fn_gemm128_,       "gemm_i8_128x128")            ||
            !get_fn(mod_gemm_,   fn_gemm64_,        "gemm_i8_64x64")              ||
            !get_fn(mod_common_, fn_quant_warp_,    "k_quant_act_warp")           ||
            !get_fn(mod_common_, fn_quant_block_,   "k_quant_act_block")          ||
            !get_fn(mod_common_, fn_im2col_q_,      "k_im2col_quant_pconv_warp")  ||
            !get_fn(mod_common_, fn_merge_q_,       "k_merge_quant_pconv_warp")   ||
            !get_fn(mod_common_, fn_pack2_q_,       "k_pack2x2_quant")            ||
            !get_fn(mod_common_, fn_unpack2_,       "k_unpack2x2")                ||
            !get_fn(mod_common_, fn_cat960_q_,      "k_concat960_quant")          ||
            !get_fn(mod_common_, fn_dw960_q_,       "k_dwconv3x3_quant_960")      ||
            !get_fn(mod_common_, fn_conv4_u8_f16_,  "k_conv4x4_down_u8_f16")      ||
            !get_fn(mod_common_, fn_quant_f16_w_,   "k_quant_act_f16_warp")       ||
            !get_fn(mod_common_, fn_quant_f16_b_,   "k_quant_act_f16_block")      ||
            !get_fn(mod_common_, fn_im2col_q_f16_,  "k_im2col_quant_pconv_f16_warp") ||
            !get_fn(mod_common_, fn_merge_q_f16_,   "k_merge_quant_pconv_f16_warp")  ||
            !get_fn(mod_common_, fn_pack2_q_f16_,   "k_pack2x2_quant_f16")        ||
            !get_fn(mod_common_, fn_unpack2_f16_,   "k_unpack2x2_f16")            ||
            !get_fn(mod_common_, fn_deconv4_u8_f16_,"k_deconv4x4_up_u8_f16")      ||
            !get_fn(mod_common_, fn_attn_,          "k_cross_attn")               ||
            !get_fn(mod_common_, fn_extract_s1_,    "k_extract_s1_ctx")           ||
            !get_fn(mod_common_, fn_extract_y_,     "k_extract_y_s1_s2")          ||
            !get_fn(mod_common_, fn_trans_12_,      "k_trans_s1_to_s2")           ||
            !get_fn(mod_common_, fn_trans_23_,      "k_trans_s2_to_s3")           ||
            !get_fn(mod_common_, fn_enc_step_,      "k_encode_step")              ||
            !get_fn(mod_common_, fn_gather_sidx_,   "k_gather_step_sidx")         ||
            !get_fn(mod_common_, fn_scatter_yq_,    "k_scatter_yq_add_mn")) {
            err = "cuModuleGetFunction failed for embedded PTX";
            return false;
        }

        if (cu_.cuStreamCreate(&stream_main_, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
            cu_.cuStreamCreate(&stream_xfer_, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
            err = "cuStreamCreate failed";
            return false;
        }
        cu_.cuEventCreate(&ev_sidx_ready_,  CU_EVENT_DISABLE_TIMING);
        cu_.cuEventCreate(&ev_sidx_copied_, CU_EVENT_DISABLE_TIMING);
        cu_.cuEventCreate(&ev_yq_copied_,   CU_EVENT_DISABLE_TIMING);
        for (auto& ev : ev_enc_) cu_.cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING);

        if (!upload_all_weights(err)) return false;
        return true;
    }

    bool is_gpu() const override { return true; }
    std::string device_name() const override { return dev_name_; }

    // ---- Buffer Management ----

    static inline uint32_t calc_band_hy(uint32_t Hy, uint32_t Wp, uint64_t max_band_px, uint32_t halo_ly, bool force_tile) {
        if (force_tile) {
            uint32_t b = std::max(4u, std::min(Hy / 2u, 16u));
            b = std::max(4u, (b / 4u) * 4u);
            return std::min(Hy, b);
        }
        uint64_t total_hy = max_band_px / (16ull * std::max(1u, Wp));
        uint32_t pad2 = 2u * halo_ly;
        uint32_t out_hy = (total_hy > pad2 + 4ull) ? (uint32_t)(total_hy - pad2) : 4u;
        out_hy = std::max(4u, (out_hy / 4u) * 4u);
        return std::min(Hy, out_hy);
    }

    void release_all_scratch() {
        if (stream_main_) cu_.cuStreamSynchronize(stream_main_);
        if (stream_xfer_) cu_.cuStreamSynchronize(stream_xfer_);
        auto rel = [&](CuBuf& b) {
            if (b.ptr) { cu_.cuMemFree(b.ptr); b.ptr = 0; b.bytes = 0; }
        };
        auto relp = [&](CuPinned& p) {
            if (p.ptr) { cu_.cuMemFreeHost(p.ptr); p.ptr = nullptr; p.bytes = 0; }
        };
        rel(q_i8_);       rel(q_sc_);       rel(q_mn_);
        rel(tmp_n1_);     rel(tmp2_);       rel(pack_buf_);
        rel(buf_a_);      rel(buf_b_);      rel(rgb_in_);    rel(rgba_out_);
        rel(y_gpu_);      rel(y_s2_g_);     rel(y_s1_g_);    rel(common_g_);
        rel(attn_q_);     rel(attn_k_);     rel(attn_v_);    rel(attn_o_);
        rel(ctx_next_g_); rel(ctx_out_g_);  rel(ctx_new_g_);
        rel(yhat_g_);     rel(yhat_s1_g_);  rel(yhat_s2_g_);
        rel(enc_yq_g_);   rel(enc_sidx_g_); rel(dec_sidx_g_); rel(dec_yq_g_);
        relp(pin_rgb_);   relp(pin_rgba_);  relp(pin_z_);    relp(pin_yq_); relp(pin_sidx_);
        oom_ = false;
    }

    bool ensure_buf(CuBuf& b, size_t bytes) {
        size_t sz = (size_t)align256(std::max<size_t>(bytes, 256));
        if (b.ptr && b.bytes >= sz) return true;
        if (b.ptr) { cu_.cuMemFree(b.ptr); b.ptr = 0; b.bytes = 0; }
        if (cu_.cuMemAlloc(&b.ptr, sz) != CUDA_SUCCESS) { oom_ = true; return false; }
        b.bytes = sz;
        return true;
    }

    bool ensure_pinned(CuPinned& p, size_t bytes) {
        size_t sz = (size_t)align256(std::max<size_t>(bytes, 4096));
        if (p.ptr && p.bytes >= sz) return true;
        if (p.ptr) { cu_.cuMemFreeHost(p.ptr); p.ptr = nullptr; p.bytes = 0; }
        if (cu_.cuMemHostAlloc(&p.ptr, sz, 0) != CUDA_SUCCESS) { oom_ = true; return false; }
        p.bytes = sz;
        return true;
    }

    bool upload_all_weights(std::string& err) {
        std::vector<uint8_t> blob;
        blob.reserve(96 * 1024 * 1024);

        auto push_bytes = [&](const void* ptr, size_t nbytes) -> uint64_t {
            uint64_t off = align256(blob.size());
            blob.resize((size_t)(off + nbytes), 0);
            std::memcpy(blob.data() + off, ptr, nbytes);
            return off;
        };

        struct PQL { CuQLinear* dst; uint64_t w, s, ws, b; };
        struct PDW { CuDWConvRB* dst; uint64_t dw_w, dw_b; };
        std::vector<PQL> pqls;
        std::vector<PDW> pdws;

        auto stage_ql = [&](const QLinearWeights& src, CuQLinear& dst) {
            dst.N = (uint32_t)src.N; dst.K = (uint32_t)src.K;
            pqls.push_back({&dst,
                push_bytes(src.w_raw,  (size_t)src.N * src.K),
                push_bytes(src.scale,  (size_t)src.N * sizeof(float)),
                push_bytes(src.wsum_s, (size_t)src.N * sizeof(float)),
                push_bytes(src.bias,   (size_t)src.N * sizeof(float))});
        };
        auto stage_pconv = [&](const PConvRBWeights& src, CuPConvRB& dst) {
            dst.C = (uint32_t)src.C; dst.N1 = (uint32_t)src.N1;
            stage_ql(src.pconv, dst.pconv); stage_ql(src.c1, dst.c1); stage_ql(src.c2, dst.c2);
        };
        auto stage_dw = [&](const DWConvRBWeights& src, CuDWConvRB& dst) {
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

        auto stage_attn = [&](const CrossAttnWeights& s, CuCrossAttn& d) {
            d.C = (uint32_t)s.C; d.ws = (uint32_t)s.window_size; d.heads = (uint32_t)s.num_heads;
            stage_ql(s.q, d.q); stage_ql(s.k, d.k); stage_ql(s.v, d.v); stage_ql(s.o, d.o);
        };
        stage_attn(m_.attn_s1, attn_s1_);
        stage_attn(m_.attn_s2, attn_s2_);
        stage_attn(m_.attn_s3, attn_s3_);

        stage_ql(m_.ctx0, ctx0_);
        stage_ql(m_.ctx1, ctx1_);

        uint64_t off_scale_tbl = push_bytes(m_.scale_lookup.table, 64 * sizeof(float));

        if (!ensure_buf(weight_buf_, blob.size())) { err = "cuMemAlloc weights failed"; return false; }
        if (cu_.cuMemcpyHtoD(weight_buf_.ptr, blob.data(), blob.size()) != CUDA_SUCCESS) {
            err = "cuMemcpyHtoD weights failed"; return false;
        }

        CUdeviceptr base = weight_buf_.ptr;
        for (auto& pq : pqls) {
            pq.dst->w = base + pq.w; pq.dst->s = base + pq.s;
            pq.dst->ws = base + pq.ws; pq.dst->b = base + pq.b;
        }
        for (auto& pd : pdws) {
            pd.dst->dw_w = base + pd.dw_w; pd.dst->dw_b = base + pd.dw_b;
        }
        ga_c0_w_ = base + off_ga_c0_w; ga_c0_b_ = base + off_ga_c0_b;
        gs_cl_w_ = base + off_gs_cl_w; gs_cl_b_ = base + off_gs_cl_b;
        scale_tbl_ = base + off_scale_tbl;
        for (int i = 0; i < 10; ++i) adapt_[i] = base + off_adapt[i];
        return true;
    }

    // ---- Kernel Launch Primitives ----

    void launch_gemm_prequant(uint32_t M, const CuQLinear& W, CUdeviceptr out_ptr,
                              uint32_t flags = 0, CUdeviceptr res_ptr = 0, CUdeviceptr adapt_ptr = 0,
                              uint32_t out_stride = 0, uint32_t out_offset = 0,
                              uint32_t q_row_off = 0) {
        if (oom_) return;
        CUdeviceptr a_p   = q_i8_.ptr + (size_t)q_row_off * W.K;
        CUdeviceptr sc_p  = q_sc_.ptr + (size_t)q_row_off * 4u;
        CUdeviceptr mn_p  = q_mn_.ptr + (size_t)q_row_off * 4u;
        CUdeviceptr res_p = res_ptr ? res_ptr : W.b;
        CUdeviceptr adp_p = adapt_ptr ? adapt_ptr : W.b;
        uint32_t N = W.N, K = W.K;
        void* args[] = {
            &a_p, (void*)&W.w, &sc_p, &mn_p,
            (void*)&W.s, (void*)&W.ws, (void*)&W.b, &res_p, &adp_p, &out_ptr,
            &M, &N, &K, &flags, &out_stride, &out_offset
        };
        // Smart tile selection (empirically tuned on RTX 3070!):
        // 64x64 wins when N <= 768 or M <= 512 (4 CTAs/SM, minimal tile waste); 128x128 wins for large 960/1920 layers (95-107 TOPS)!
        if (N <= 768u || M <= 512u) {
            cu_.cuLaunchKernel(fn_gemm64_, (N + 63u) / 64u, (M + 63u) / 64u, 1, 128, 1, 1, 0, stream_main_, args, nullptr);
        } else {
            cu_.cuLaunchKernel(fn_gemm128_, (N + 127u) / 128u, (M + 127u) / 128u, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
        }
    }

    void launch_quant_act(CUdeviceptr x_ptr, uint32_t M, uint32_t K_in, uint32_t K_pad) {
        if (oom_) return;
        if (!ensure_buf(q_i8_, (size_t)M * K_pad) ||
            !ensure_buf(q_sc_, (size_t)M * 4) ||
            !ensure_buf(q_mn_, (size_t)M * 4)) return;
        void* args[] = { &x_ptr, &q_i8_.ptr, &q_sc_.ptr, &q_mn_.ptr, &M, &K_in, &K_pad };
        if (K_in <= 512u) {
            cu_.cuLaunchKernel(fn_quant_warp_, (M + 7u) / 8u, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
        } else {
            cu_.cuLaunchKernel(fn_quant_block_, M, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
        }
    }

    void launch_qlinear(CUdeviceptr x_ptr, uint32_t M, const CuQLinear& W, CUdeviceptr out_ptr,
                        uint32_t flags = 0, CUdeviceptr res_ptr = 0, CUdeviceptr adapt_ptr = 0,
                        uint32_t K_in_override = 0, uint32_t out_stride = 0, uint32_t out_offset = 0) {
        if (oom_) return;
        uint32_t K_in = (K_in_override > 0) ? K_in_override : W.K;
        launch_quant_act(x_ptr, M, K_in, W.K);
        launch_gemm_prequant(M, W, out_ptr, flags, res_ptr, adapt_ptr, out_stride, out_offset);
    }

    void launch_conv2x2_down(CUdeviceptr in_ptr, uint32_t H, uint32_t W, uint32_t Cin, const CuQLinear& Wq, CUdeviceptr out_ptr) {
        if (oom_) return;
        uint32_t M = (H / 2u) * (W / 2u);
        if (!ensure_buf(q_i8_, (size_t)M * Wq.K) ||
            !ensure_buf(q_sc_, (size_t)M * 4) ||
            !ensure_buf(q_mn_, (size_t)M * 4)) return;
        void* args[] = { &in_ptr, &q_i8_.ptr, &q_sc_.ptr, &q_mn_.ptr, &H, &W, &Cin };
        cu_.cuLaunchKernel(fn_pack2_q_, M, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
        launch_gemm_prequant(M, Wq, out_ptr);
    }

    void launch_deconv2x2_up(CUdeviceptr in_ptr, uint32_t H, uint32_t W, uint32_t Cout, const CuQLinear& Wq, CUdeviceptr out_ptr) {
        if (oom_) return;
        uint32_t M = H * W;
        if (!ensure_buf(pack_buf_, (size_t)M * 4u * Cout * 4u)) return;
        launch_qlinear(in_ptr, M, Wq, pack_buf_.ptr);
        if (oom_) return;
        uint32_t total = M * 4u * (Cout / 4u);
        void* args[] = { &pack_buf_.ptr, &out_ptr, &H, &W, &Cout };
        cu_.cuLaunchKernel(fn_unpack2_, (total + 255u) / 256u, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
    }

    // Zero-im2col, zero-copy-x PConvRB! Saves >1 GB VRAM traffic per block at 1080p!
    void launch_pconv_rb(CuBuf& x_buf, uint32_t H, uint32_t W, const CuPConvRB& rb) {
        if (oom_) return;
        uint32_t C = rb.C, N1 = rb.N1;
        uint32_t M = H * W;
        if (!ensure_buf(tmp_n1_, (size_t)M * N1 * 4u)) return;

        // 1. Fused im2col(3x3, N1) + quant_act -> gemm(pconv) -> tmp_n1_[M, N1] (row-stripped to bound q_i8 VRAM!)
        uint32_t strip_rows = std::max(1u, std::min(H, 65536u / std::max(1u, W)));
        for (uint32_t y0 = 0; y0 < H && !oom_; y0 += strip_rows) {
            uint32_t rows = std::min(strip_rows, H - y0);
            uint32_t ms = rows * W;
            if (!ensure_buf(q_i8_, (size_t)ms * rb.pconv.K) ||
                !ensure_buf(q_sc_, (size_t)ms * 4u) ||
                !ensure_buf(q_mn_, (size_t)ms * 4u)) return;
            uint32_t K_pad = rb.pconv.K;
            void* args[] = { &x_buf.ptr, &q_i8_.ptr, &q_sc_.ptr, &q_mn_.ptr, &H, &W, &C, &N1, &K_pad, &y0, &rows };
            cu_.cuLaunchKernel(fn_im2col_q_, (ms + 7u) / 8u, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
            CUdeviceptr dst_n1 = tmp_n1_.ptr + (size_t)y0 * W * N1 * 4u;
            launch_gemm_prequant(ms, rb.pconv, dst_n1);
        }

        // 2. Chunked: fused merge_quant([tmp_n1, x]) -> c1(LReLU) -> c2(+Res x)
        uint32_t chunk_m = std::min(M, 65536u);
        if (!ensure_buf(tmp2_, (size_t)chunk_m * rb.c1.N * 4u)) return;
        for (uint32_t m0 = 0; m0 < M && !oom_; m0 += chunk_m) {
            uint32_t cm = std::min(chunk_m, M - m0);
            if (!ensure_buf(q_i8_, (size_t)cm * C) ||
                !ensure_buf(q_sc_, (size_t)cm * 4u) ||
                !ensure_buf(q_mn_, (size_t)cm * 4u)) return;
            CUdeviceptr p_n1 = tmp_n1_.ptr + (size_t)m0 * N1 * 4u;
            CUdeviceptr p_x  = x_buf.ptr   + (size_t)m0 * C * 4u;
            void* margs[] = { &p_n1, &p_x, &q_i8_.ptr, &q_sc_.ptr, &q_mn_.ptr, &cm, &C, &N1 };
            cu_.cuLaunchKernel(fn_merge_q_, (cm + 7u) / 8u, 1, 1, 256, 1, 1, 0, stream_main_, margs, nullptr);

            launch_gemm_prequant(cm, rb.c1, tmp2_.ptr, 1u); // LeakyReLU
            launch_qlinear(tmp2_.ptr, cm, rb.c2, p_x, 2u, p_x); // + Residual x
        }
    }

    // Fused DWConv3x3(960)+quant_act + fused (+Res)*Adapt epilogue! (ZERO tmp1 buffer, ZERO mul_channel!)
    void launch_dwconv_rb(CuBuf& x_buf, uint32_t H, uint32_t W, const CuDWConvRB& rb, CUdeviceptr post_mul = 0) {
        if (oom_) return;
        uint32_t M = H * W;
        if (!ensure_buf(q_i8_, (size_t)M * 960u) ||
            !ensure_buf(q_sc_, (size_t)M * 4u) ||
            !ensure_buf(q_mn_, (size_t)M * 4u)) return;

        void* dargs[] = { &x_buf.ptr, (void*)&rb.dw_w, (void*)&rb.dw_b, &q_i8_.ptr, &q_sc_.ptr, &q_mn_.ptr, &H, &W };
        cu_.cuLaunchKernel(fn_dw960_q_, (W + 7u) / 8u, H, 1, 256, 1, 1, 0, stream_main_, dargs, nullptr);

        uint32_t flags = post_mul ? (2u | 4u) : 2u;
        if (M <= 65536u) {
            if (!ensure_buf(tmp2_, (size_t)M * rb.c1.N * 4u)) return;
            launch_gemm_prequant(M, rb.c1, tmp2_.ptr, 1u);
            launch_qlinear(tmp2_.ptr, M, rb.c2, x_buf.ptr, flags, x_buf.ptr, post_mul);
        } else {
            const uint32_t chunk_m = 65536u;
            if (!ensure_buf(tmp2_, (size_t)chunk_m * rb.c1.N * 4u)) return;
            for (uint32_t m0 = 0; m0 < M && !oom_; m0 += chunk_m) {
                uint32_t cm = std::min(chunk_m, M - m0);
                launch_gemm_prequant(cm, rb.c1, tmp2_.ptr, 1u, 0, 0, 0, 0, m0);
                if (!ensure_buf(pack_buf_, (size_t)cm * rb.c2.K) ||
                    !ensure_buf(attn_q_,   (size_t)cm * 4u) ||
                    !ensure_buf(attn_k_,   (size_t)cm * 4u)) return;
                uint32_t k_in = rb.c2.K, k_pad = rb.c2.K;
                void* qargs[] = { &tmp2_.ptr, &pack_buf_.ptr, &attn_q_.ptr, &attn_k_.ptr, &cm, &k_in, &k_pad };
                cu_.cuLaunchKernel(fn_quant_block_, cm, 1, 1, 256, 1, 1, 0, stream_main_, qargs, nullptr);

                CUdeviceptr x_p   = x_buf.ptr + (size_t)m0 * 960u * 4u;
                CUdeviceptr adp_p = post_mul ? post_mul : rb.c2.b;
                uint32_t N = rb.c2.N, K = rb.c2.K, z0 = 0u;
                void* gargs[] = {
                    &pack_buf_.ptr, (void*)&rb.c2.w, &attn_q_.ptr, &attn_k_.ptr,
                    (void*)&rb.c2.s, (void*)&rb.c2.ws, (void*)&rb.c2.b, &x_p, &adp_p, &x_p,
                    &cm, &N, &K, &flags, &z0, &z0
                };
                if (N <= 768u || cm <= 512u) {
                    cu_.cuLaunchKernel(fn_gemm64_, (N + 63u) / 64u, (cm + 63u) / 64u, 1, 128, 1, 1, 0, stream_main_, gargs, nullptr);
                } else {
                    cu_.cuLaunchKernel(fn_gemm128_, (N + 127u) / 128u, (cm + 127u) / 128u, 1, 256, 1, 1, 0, stream_main_, gargs, nullptr);
                }
            }
        }
    }

    void launch_spatial_prior(CuBuf& buf, uint32_t H, uint32_t W,
                              const std::vector<CuDWConvRB>& b1,
                              const std::vector<CuDWConvRB>& b2,
                              const CuQLinear& out_conv,
                              CUdeviceptr adapt_ptr,
                              CuBuf& out_640) {
        for (size_t k = 0; k < b1.size() && !oom_; ++k) {
            launch_dwconv_rb(buf, H, W, b1[k], (k + 1 == b1.size()) ? adapt_ptr : 0);
        }
        for (size_t k = 0; k < b2.size() && !oom_; ++k) {
            launch_dwconv_rb(buf, H, W, b2[k], 0);
        }
        if (!oom_) launch_qlinear(buf.ptr, H * W, out_conv, out_640.ptr);
    }

    void launch_cross_attn(CuBuf& x_t, CuBuf& h_prev, uint32_t H, uint32_t W,
                           const CuCrossAttn& a, CuBuf& h_out) {
        if (oom_) return;
        uint32_t M = H * W;
        float inv_sqrt = 1.0f / std::sqrt(20.0f);
        uint32_t aC = a.C, aWin = a.ws, aHeads = a.heads;

        auto run_attn_band = [&](uint32_t y0, uint32_t bh) {
            uint32_t bm = bh * W;
            size_t bytes = (size_t)bm * a.C * 4u;
            size_t row_off = (size_t)y0 * W * a.C * 4u;
            if (!ensure_buf(tmp2_,  bytes * 3u) ||
                !ensure_buf(buf_a_, bytes)) return;
            CUdeviceptr ptr_q = tmp2_.ptr;
            CUdeviceptr ptr_k = tmp2_.ptr + bytes;
            CUdeviceptr ptr_v = tmp2_.ptr + bytes * 2u;
            CUdeviceptr ptr_o = buf_a_.ptr;
            CUdeviceptr out_p = h_out.ptr + row_off;

            launch_quant_act(x_t.ptr + row_off, bm, a.C, a.q.K);
            launch_gemm_prequant(bm, a.q, ptr_q);
            launch_gemm_prequant(bm, a.o, ptr_o);

            launch_quant_act(h_prev.ptr + row_off, bm, a.C, a.k.K);
            launch_gemm_prequant(bm, a.k, ptr_k);
            launch_gemm_prequant(bm, a.v, ptr_v);
            if (oom_) return;

            uint32_t groups = (bh / aWin) * (W / aWin) * aHeads;
            void* args[] = { &ptr_q, &ptr_k, &ptr_v, &ptr_o, &out_p,
                             &bh, &W, &aC, &aWin, &aHeads, &inv_sqrt };
            cu_.cuLaunchKernel(fn_attn_, groups, 1, 1, 64, 1, 1, 0, stream_main_, args, nullptr);
        };

        if (M <= 65536u) {
            run_attn_band(0u, H);
        } else {
            uint32_t band_h = std::max(a.ws, (65536u / std::max(1u, W)) / a.ws * a.ws);
            band_h = std::min(H, band_h);
            for (uint32_t y0 = 0; y0 < H && !oom_; y0 += band_h) {
                run_attn_band(y0, std::min(band_h, H - y0));
            }
        }
    }

    void launch_adaptor(CuBuf& ctx640, CuBuf& yhat320, uint32_t M, const CuQLinear& adp, CuBuf& out960) {
        if (oom_) return;
        if (!ensure_buf(q_i8_, (size_t)M * 960u) ||
            !ensure_buf(q_sc_, (size_t)M * 4u) ||
            !ensure_buf(q_mn_, (size_t)M * 4u)) return;
        void* args[] = { &ctx640.ptr, &yhat320.ptr, &q_i8_.ptr, &q_sc_.ptr, &q_mn_.ptr, &M };
        cu_.cuLaunchKernel(fn_cat960_q_, M, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
        launch_gemm_prequant(M, adp, out960.ptr);
    }

    // ---- FP16 Transform Primitives for g_a & g_s (2x less VRAM traffic!) ----

    void launch_quant_act_f16(CUdeviceptr x_ptr, uint32_t M, uint32_t K_in, uint32_t K_pad) {
        if (oom_) return;
        if (!ensure_buf(q_i8_, (size_t)M * K_pad) ||
            !ensure_buf(q_sc_, (size_t)M * 4u) ||
            !ensure_buf(q_mn_, (size_t)M * 4u)) return;
        void* args[] = { &x_ptr, &q_i8_.ptr, &q_sc_.ptr, &q_mn_.ptr, &M, &K_in, &K_pad };
        if (K_in <= 512u) {
            cu_.cuLaunchKernel(fn_quant_f16_w_, (M + 7u) / 8u, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
        } else {
            cu_.cuLaunchKernel(fn_quant_f16_b_, M, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
        }
    }

    void launch_conv2x2_down_f16(CUdeviceptr in_ptr, uint32_t H, uint32_t W, uint32_t Cin, const CuQLinear& Wq, CUdeviceptr out_ptr, bool out_fp16) {
        if (oom_) return;
        uint32_t M = (H / 2u) * (W / 2u);
        if (!ensure_buf(q_i8_, (size_t)M * Wq.K) ||
            !ensure_buf(q_sc_, (size_t)M * 4u) ||
            !ensure_buf(q_mn_, (size_t)M * 4u)) return;
        void* args[] = { &in_ptr, &q_i8_.ptr, &q_sc_.ptr, &q_mn_.ptr, &H, &W, &Cin };
        cu_.cuLaunchKernel(fn_pack2_q_f16_, M, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
        launch_gemm_prequant(M, Wq, out_ptr, out_fp16 ? 8u : 0u);
    }

    void launch_deconv2x2_up_f16(CUdeviceptr in_ptr, uint32_t H, uint32_t W, uint32_t Cout, const CuQLinear& Wq, CUdeviceptr out_ptr, bool in_fp16) {
        if (oom_) return;
        uint32_t M = H * W;
        if (!ensure_buf(pack_buf_, (size_t)M * 4u * Cout * 2u)) return;
        if (in_fp16) launch_quant_act_f16(in_ptr, M, Wq.K, Wq.K);
        else         launch_quant_act(in_ptr, M, Wq.K, Wq.K);
        launch_gemm_prequant(M, Wq, pack_buf_.ptr, 8u);
        if (oom_) return;
        uint32_t total = M * 4u * (Cout / 4u);
        void* args[] = { &pack_buf_.ptr, &out_ptr, &H, &W, &Cout };
        cu_.cuLaunchKernel(fn_unpack2_f16_, (total + 255u) / 256u, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
    }

    bool launch_pconv_rb_f16(CuBuf& x_buf, uint32_t H, uint32_t W, const CuPConvRB& rb, bool check_cancel = false) {
        uint32_t C = rb.C, N1 = rb.N1, M = H * W;
        if (!ensure_buf(tmp_n1_, (size_t)M * N1 * 2u)) return false;

        uint32_t strip_rows = std::max(1u, std::min(H, 65536u / std::max(1u, W)));
        for (uint32_t y0 = 0; y0 < H; y0 += strip_rows) {
            if (check_cancel && is_cancelled()) return false;
            uint32_t rows = std::min(strip_rows, H - y0);
            uint32_t ms = rows * W;
            if (!ensure_buf(q_i8_, (size_t)ms * rb.pconv.K) ||
                !ensure_buf(q_sc_, (size_t)ms * 4u) ||
                !ensure_buf(q_mn_, (size_t)ms * 4u)) return false;
            uint32_t K_pad = rb.pconv.K;
            void* args[] = { &x_buf.ptr, &q_i8_.ptr, &q_sc_.ptr, &q_mn_.ptr, &H, &W, &C, &N1, &K_pad, &y0, &rows };
            cu_.cuLaunchKernel(fn_im2col_q_f16_, (ms + 7u) / 8u, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
            CUdeviceptr dst_n1 = tmp_n1_.ptr + (size_t)y0 * W * N1 * 2u;
            launch_gemm_prequant(ms, rb.pconv, dst_n1, 8u);
        }

        uint32_t chunk_m = std::min(M, 65536u);
        if (!ensure_buf(tmp2_, (size_t)chunk_m * rb.c1.N * 2u)) return false;
        for (uint32_t m0 = 0; m0 < M; m0 += chunk_m) {
            if (check_cancel && is_cancelled()) return false;
            uint32_t cm = std::min(chunk_m, M - m0);
            if (!ensure_buf(q_i8_, (size_t)cm * C) ||
                !ensure_buf(q_sc_, (size_t)cm * 4u) ||
                !ensure_buf(q_mn_, (size_t)cm * 4u)) return false;
            CUdeviceptr p_n1 = tmp_n1_.ptr + (size_t)m0 * N1 * 2u;
            CUdeviceptr p_x  = x_buf.ptr   + (size_t)m0 * C * 2u;
            void* margs[] = { &p_n1, &p_x, &q_i8_.ptr, &q_sc_.ptr, &q_mn_.ptr, &cm, &C, &N1 };
            cu_.cuLaunchKernel(fn_merge_q_f16_, (cm + 7u) / 8u, 1, 1, 256, 1, 1, 0, stream_main_, margs, nullptr);

            launch_gemm_prequant(cm, rb.c1, tmp2_.ptr, 1u | 8u); // LeakyReLU + FP16 out
            launch_quant_act_f16(tmp2_.ptr, cm, rb.c2.K, rb.c2.K);
            launch_gemm_prequant(cm, rb.c2, p_x, 2u | 8u, p_x);  // + FP16 Res -> FP16 out
        }
        return true;
    }

    // ---- Subnetworks ----

    bool gpu_g_a(const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t stride, uint32_t Hp, uint32_t Wp, std::string& err) {
        const bool prog = has_progress_cb();
        const bool huge = ((uint64_t)Hp * Wp >= 10000000ull);
        const bool use_tiled = ((uint64_t)Hp * Wp > 22000000ull) || force_tile_g_;
        uint32_t pad_l = (Wp - w) / 2u, pad_t = (Hp - h) / 2u;

        if (!use_tiled) {
            auto stage_sync = [&](int32_t pm, int32_t cap, const char* lbl) -> bool {
                if (prog || huge) cu_.cuStreamSynchronize(stream_main_);
                if (prog && !report_progress(pm, cap, lbl)) { err = "Cancelled by user"; return false; }
                return true;
            };

            size_t rgb_bytes = (size_t)h * stride;
            if (!ensure_pinned(pin_rgb_, rgb_bytes) || !ensure_buf(rgb_in_, rgb_bytes)) {
                err = "GPU_OOM: input image buffer"; return false;
            }
            std::memcpy(pin_rgb_.ptr, rgb, rgb_bytes);
            cu_.cuMemcpyHtoDAsync(rgb_in_.ptr, pin_rgb_.ptr, rgb_bytes, stream_main_);

            uint32_t h1 = Hp / 2u, w1 = Wp / 2u;
            if (!ensure_buf(buf_b_, (size_t)h1 * w1 * 96u * 2u)) { err = "GPU_OOM: g_a stage 1"; return false; }
            {
                void* args[] = { &rgb_in_.ptr, &ga_c0_w_, &ga_c0_b_, &buf_b_.ptr, &w, &h, &stride, &Wp, &Hp, &pad_l, &pad_t };
                cu_.cuLaunchKernel(fn_conv4_u8_f16_, (w1 + 7u) / 8u, h1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
            }
            if (!launch_pconv_rb_f16(buf_b_, h1, w1, ga_rb0_, prog)) {
                cu_.cuStreamSynchronize(stream_main_);
                err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: g_a rb0"; return false;
            }
            if (huge && !stage_sync(70, 135, "Analyzing image (1 of 4)...")) return false;
            if (!launch_pconv_rb_f16(buf_b_, h1, w1, ga_rb1_, prog)) {
                cu_.cuStreamSynchronize(stream_main_);
                err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: g_a rb1"; return false;
            }
            if (!stage_sync(135, 240, "Analyzing image (2 of 4)...")) return false;

            uint32_t h2 = h1 / 2u, w2 = w1 / 2u;
            if (!ensure_buf(buf_a_, (size_t)h2 * w2 * 192u * 2u)) { err = "GPU_OOM: g_a stage 2"; return false; }
            launch_conv2x2_down_f16(buf_b_.ptr, h1, w1, 96u, ga_d1_, buf_a_.ptr, true);
            if (oom_ || !launch_pconv_rb_f16(buf_a_, h2, w2, ga_rb2_, prog) ||
                !launch_pconv_rb_f16(buf_a_, h2, w2, ga_rb3_, prog)) {
                cu_.cuStreamSynchronize(stream_main_);
                err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: g_a stage 2"; return false;
            }
            if (!stage_sync(240, 295, "Analyzing image (3 of 4)...")) return false;

            uint32_t h3 = h2 / 2u, w3 = w2 / 2u;
            if (!ensure_buf(buf_b_, (size_t)h3 * w3 * 384u * 2u)) { err = "GPU_OOM: g_a stage 3"; return false; }
            launch_conv2x2_down_f16(buf_a_.ptr, h2, w2, 192u, ga_d2_, buf_b_.ptr, true);
            for (size_t k = 0; k < ga_rbm_.size(); ++k) {
                if (oom_ || !launch_pconv_rb_f16(buf_b_, h3, w3, ga_rbm_[k], prog)) {
                    cu_.cuStreamSynchronize(stream_main_);
                    err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: g_a stage 3"; return false;
                }
                if (k == 1 && !stage_sync(295, 350, "Analyzing image (4 of 4)...")) return false;
            }

            uint32_t h4 = h3 / 2u, w4 = w3 / 2u;
            if (!ensure_buf(y_gpu_, (size_t)h4 * w4 * 320u * 4u)) { err = "GPU_OOM: latent buffer"; return false; }
            launch_conv2x2_down_f16(buf_b_.ptr, h3, w3, 384u, ga_d3_, y_gpu_.ptr, false);
            if (oom_) { err = "GPU_OOM: g_a stage 4"; return false; }
            return true;
        }

        // Exact bit-identical band-tiled g_a (±4 latent row = ±64 px halo, caps VRAM < 1 GiB even on 100+ MP!)
        uint32_t Hy = Hp / 16u, Wy = Wp / 16u;
        if (!ensure_buf(y_gpu_, (size_t)Hy * Wy * 320u * 4u)) { err = "GPU_OOM: latent buffer"; return false; }
        const uint32_t HALO_LY = (uint32_t)((m_.hdr.g_mid_blocks + 3u) / 2u) + 1u;
        uint32_t band_Hy = calc_band_hy(Hy, Wp, 16000000ull, HALO_LY, force_tile_g_);
        uint32_t num_bands = (Hy + band_Hy - 1u) / band_Hy;

        for (uint32_t bi = 0; bi < num_bands; ++bi) {
            uint32_t ly0 = bi * band_Hy;
            uint32_t ly1 = std::min(Hy, ly0 + band_Hy);
            uint32_t top_lh = (ly0 > 0u) ? std::min(ly0, HALO_LY) : 0u;
            uint32_t bot_lh = (ly1 < Hy) ? std::min(Hy - ly1, HALO_LY) : 0u;
            uint32_t in_y0 = (ly0 - top_lh) * 16u;
            uint32_t in_y1 = (ly1 + bot_lh) * 16u;
            uint32_t bHp = in_y1 - in_y0;
            uint32_t bh1 = bHp / 2u, w1 = Wp / 2u;
            uint32_t bh2 = bh1 / 2u, w2 = w1 / 2u;
            uint32_t bh3 = bh2 / 2u, w3 = w2 / 2u;
            uint32_t bHy = bh3 / 2u;

            if (prog) {
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "Analyzing image (%u of %u)...", bi + 1u, num_bands);
                int32_t pm  = 1 + (int32_t)((349ull * bi) / num_bands);
                int32_t cap = 1 + (int32_t)((349ull * (bi + 1u)) / num_bands);
                if (!report_progress(pm, cap, lbl)) { err = "Cancelled by user"; return false; }
            }

            int rgb_y0 = std::clamp((int)in_y0 - (int)pad_t, 0, (int)h);
            int rgb_y1 = std::clamp((int)in_y1 - (int)pad_t + 2, rgb_y0, (int)h);
            uint32_t band_h_rgb = (uint32_t)(rgb_y1 - rgb_y0);
            uint32_t band_pad_t = (band_h_rgb > 0u) ? (uint32_t)((int)pad_t + rgb_y0 - (int)in_y0) : 0u;
            size_t rgb_bytes = std::max<size_t>(256u, (size_t)band_h_rgb * stride);
            if (!ensure_pinned(pin_rgb_, rgb_bytes) || !ensure_buf(rgb_in_, rgb_bytes)) {
                err = "GPU_OOM: tiled input buffer"; return false;
            }
            if (band_h_rgb > 0u) {
                std::memcpy(pin_rgb_.ptr, rgb + (size_t)rgb_y0 * stride, (size_t)band_h_rgb * stride);
                cu_.cuMemcpyHtoDAsync(rgb_in_.ptr, pin_rgb_.ptr, (size_t)band_h_rgb * stride, stream_main_);
            }

            if (!ensure_buf(buf_b_, (size_t)bh1 * w1 * 96u * 2u)) { err = "GPU_OOM: tiled g_a stage 1"; return false; }
            {
                void* args[] = { &rgb_in_.ptr, &ga_c0_w_, &ga_c0_b_, &buf_b_.ptr, &w, &band_h_rgb, &stride, &Wp, &bHp, &pad_l, &band_pad_t };
                cu_.cuLaunchKernel(fn_conv4_u8_f16_, (w1 + 7u) / 8u, bh1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
            }
            if (!launch_pconv_rb_f16(buf_b_, bh1, w1, ga_rb0_, prog) ||
                !launch_pconv_rb_f16(buf_b_, bh1, w1, ga_rb1_, prog)) {
                cu_.cuStreamSynchronize(stream_main_);
                err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: tiled g_a stage 1"; return false;
            }

            if (!ensure_buf(buf_a_, (size_t)bh2 * w2 * 192u * 2u)) { err = "GPU_OOM: tiled g_a stage 2"; return false; }
            launch_conv2x2_down_f16(buf_b_.ptr, bh1, w1, 96u, ga_d1_, buf_a_.ptr, true);
            if (oom_ || !launch_pconv_rb_f16(buf_a_, bh2, w2, ga_rb2_, prog) ||
                !launch_pconv_rb_f16(buf_a_, bh2, w2, ga_rb3_, prog)) {
                cu_.cuStreamSynchronize(stream_main_);
                err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: tiled g_a stage 2"; return false;
            }

            if (!ensure_buf(buf_b_, (size_t)bh3 * w3 * 384u * 2u)) { err = "GPU_OOM: tiled g_a stage 3"; return false; }
            launch_conv2x2_down_f16(buf_a_.ptr, bh2, w2, 192u, ga_d2_, buf_b_.ptr, true);
            for (size_t k = 0; k < ga_rbm_.size(); ++k) {
                if (oom_ || !launch_pconv_rb_f16(buf_b_, bh3, w3, ga_rbm_[k], prog)) {
                    cu_.cuStreamSynchronize(stream_main_);
                    err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: tiled g_a stage 3"; return false;
                }
            }

            if (!ensure_buf(buf_a_, (size_t)bHy * Wy * 320u * 4u)) { err = "GPU_OOM: tiled g_a stage 4"; return false; }
            launch_conv2x2_down_f16(buf_b_.ptr, bh3, w3, 384u, ga_d3_, buf_a_.ptr, false);
            if (oom_) { err = "GPU_OOM: tiled g_a stage 4"; return false; }

            cu_.cuMemcpyDtoDAsync(y_gpu_.ptr + (size_t)ly0 * Wy * 320u * 4u,
                                  buf_a_.ptr + (size_t)top_lh * Wy * 320u * 4u,
                                  (size_t)(ly1 - ly0) * Wy * 320u * 4u, stream_main_);
            cu_.cuStreamSynchronize(stream_main_);
        }
        return true;
    }

    void gpu_h_a(uint32_t Hy, uint32_t Wy, float* z_pinned) {
        if (oom_) return;
        size_t y_bytes = (size_t)Hy * Wy * 320u * 4u;
        if (!ensure_buf(buf_a_, y_bytes)) return;
        cu_.cuMemcpyDtoDAsync(buf_a_.ptr, y_gpu_.ptr, y_bytes, stream_main_);

        launch_pconv_rb(buf_a_, Hy, Wy, ha_rb0_);
        uint32_t h1 = Hy / 2u, w1 = Wy / 2u;
        if (oom_ || !ensure_buf(buf_b_, (size_t)h1 * w1 * 256u * 4u)) return;
        launch_conv2x2_down(buf_a_.ptr, Hy, Wy, 320u, ha_d1_, buf_b_.ptr);
        launch_pconv_rb(buf_b_, h1, w1, ha_rb1_);
        launch_pconv_rb(buf_b_, h1, w1, ha_rb2_);
        launch_pconv_rb(buf_b_, h1, w1, ha_rb3_);

        uint32_t h2 = h1 / 2u, w2 = w1 / 2u;
        if (oom_ || !ensure_buf(buf_a_, (size_t)h2 * w2 * 256u * 4u)) return;
        launch_conv2x2_down(buf_b_.ptr, h1, w1, 256u, ha_d2_, buf_a_.ptr);
        if (oom_) return;

        cu_.cuMemcpyDtoHAsync(z_pinned, buf_a_.ptr, (size_t)h2 * w2 * 256u * 4u, stream_main_);
        cu_.cuStreamSynchronize(stream_main_);
    }

    void gpu_h_s(const float* z_hat_pinned, uint32_t Hz, uint32_t Wz) {
        if (oom_) return;
        size_t z_bytes = (size_t)Hz * Wz * 256u * 4u;
        if (!ensure_buf(buf_a_, z_bytes)) return;
        cu_.cuMemcpyHtoDAsync(buf_a_.ptr, z_hat_pinned, z_bytes, stream_main_);

        uint32_t h1 = Hz * 2u, w1 = Wz * 2u;
        if (!ensure_buf(buf_b_, (size_t)h1 * w1 * 256u * 4u)) return;
        launch_deconv2x2_up(buf_a_.ptr, Hz, Wz, 256u, hs_u0_, buf_b_.ptr);
        launch_pconv_rb(buf_b_, h1, w1, hs_rb0_);
        launch_pconv_rb(buf_b_, h1, w1, hs_rb1_);
        launch_pconv_rb(buf_b_, h1, w1, hs_rb2_);

        uint32_t h2 = h1 * 2u, w2 = w1 * 2u;
        if (oom_ || !ensure_buf(common_g_, (size_t)h2 * w2 * 640u * 4u)) return;
        launch_deconv2x2_up(buf_b_.ptr, h1, w1, 640u, hs_u1_, common_g_.ptr);
        launch_pconv_rb(common_g_, h2, w2, hs_rb3_);
    }

    bool gpu_g_s_to_u8(CuBuf& y_hat_buf, uint32_t Hy, uint32_t Wy,
                       uint32_t orig_w, uint32_t orig_h, bool output_bgra, uint8_t* out_rgba, std::string& err) {
        const bool prog = has_progress_cb();
        const uint32_t Hp = Hy * 16u, Wp = Wy * 16u;
        const bool huge = ((uint64_t)Hp * Wp >= 10000000ull);
        const bool use_tiled = ((uint64_t)Hp * Wp > 22000000ull) || force_tile_g_;
        uint32_t pad_l = (Wp - orig_w) / 2u, pad_t = (Hp - orig_h) / 2u;
        uint32_t bgra_u = output_bgra ? 1u : 0u;

        if (!use_tiled) {
            auto stage_sync = [&](int32_t pm, int32_t cap, const char* lbl) -> bool {
                if (prog || huge) cu_.cuStreamSynchronize(stream_main_);
                if (prog && !report_progress(pm, cap, lbl)) { err = "Cancelled by user"; return false; }
                return true;
            };

            uint32_t h3 = Hy * 2u, w3 = Wy * 2u;
            if (!ensure_buf(buf_b_, (size_t)h3 * w3 * 384u * 2u)) { err = "GPU_OOM: g_s stage 1"; return false; }
            launch_deconv2x2_up_f16(y_hat_buf.ptr, Hy, Wy, 384u, gs_u0_, buf_b_.ptr, false);
            for (size_t k = 0; k < gs_rbm_.size(); ++k) {
                if (oom_ || !launch_pconv_rb_f16(buf_b_, h3, w3, gs_rbm_[k], prog)) {
                    cu_.cuStreamSynchronize(stream_main_);
                    err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: g_s stage 1"; return false;
                }
                if (k == 1 && !stage_sync(705, 755, "Reconstructing image (2 of 4)...")) return false;
            }
            if (!stage_sync(755, 860, "Reconstructing image (3 of 4)...")) return false;

            uint32_t h2 = h3 * 2u, w2 = w3 * 2u;
            if (!ensure_buf(buf_a_, (size_t)h2 * w2 * 192u * 2u)) { err = "GPU_OOM: g_s stage 3"; return false; }
            launch_deconv2x2_up_f16(buf_b_.ptr, h3, w3, 192u, gs_u1_, buf_a_.ptr, true);
            if (oom_ || !launch_pconv_rb_f16(buf_a_, h2, w2, gs_rb0_, prog) ||
                !launch_pconv_rb_f16(buf_a_, h2, w2, gs_rb1_, prog)) {
                cu_.cuStreamSynchronize(stream_main_);
                err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: g_s stage 3"; return false;
            }
            if (!stage_sync(860, 980, "Reconstructing image (4 of 4)...")) return false;

            uint32_t h1 = h2 * 2u, w1 = w2 * 2u;
            if (huge) {
                if (buf_b_.ptr) { cu_.cuMemFree(buf_b_.ptr); buf_b_.ptr = 0; buf_b_.bytes = 0; }
            }
            if (!ensure_buf(buf_b_, (size_t)h1 * w1 * 96u * 2u)) { err = "GPU_OOM: g_s stage 4"; return false; }
            launch_deconv2x2_up_f16(buf_a_.ptr, h2, w2, 96u, gs_u2_, buf_b_.ptr, true);
            if (oom_) { err = "GPU_OOM: g_s stage 4"; return false; }
            if (huge) {
                cu_.cuStreamSynchronize(stream_main_);
                if (buf_a_.ptr)    { cu_.cuMemFree(buf_a_.ptr);    buf_a_.ptr = 0;    buf_a_.bytes = 0; }
                if (pack_buf_.ptr) { cu_.cuMemFree(pack_buf_.ptr); pack_buf_.ptr = 0; pack_buf_.bytes = 0; }
            }
            if (!launch_pconv_rb_f16(buf_b_, h1, w1, gs_rb2_, prog)) {
                cu_.cuStreamSynchronize(stream_main_);
                err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: g_s rb2"; return false;
            }
            if (huge && !stage_sync(920, 980, "Reconstructing image (4 of 4)...")) return false;
            if (!launch_pconv_rb_f16(buf_b_, h1, w1, gs_rb3_, prog)) {
                cu_.cuStreamSynchronize(stream_main_);
                err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: g_s rb3"; return false;
            }

            size_t out_bytes = (size_t)orig_w * orig_h * 4u;
            if (!ensure_buf(rgba_out_, out_bytes) || !ensure_pinned(pin_rgba_, out_bytes)) {
                err = "GPU_OOM: output image buffer"; return false;
            }

            void* args[] = { &buf_b_.ptr, &gs_cl_w_, &gs_cl_b_, &rgba_out_.ptr,
                             &h1, &w1, &orig_w, &orig_h, &pad_l, &pad_t, &bgra_u };
            cu_.cuLaunchKernel(fn_deconv4_u8_f16_, (Wp + 15u) / 16u, (Hp + 7u) / 8u, 1, 128, 1, 1, 0, stream_main_, args, nullptr);
            cu_.cuMemcpyDtoHAsync(pin_rgba_.ptr, rgba_out_.ptr, out_bytes, stream_main_);
            cu_.cuStreamSynchronize(stream_main_);
            std::memcpy(out_rgba, pin_rgba_.ptr, out_bytes);
            return true;
        }

        // Exact bit-identical band-tiled g_s (±4 latent row = ±64 px halo, caps VRAM < 1 GiB even on 100+ MP!)
        const uint32_t HALO_LY = (uint32_t)((m_.hdr.g_mid_blocks + 3u) / 2u) + 1u;
        uint32_t band_Hy = calc_band_hy(Hy, Wp, 16000000ull, HALO_LY, force_tile_g_);
        uint32_t num_bands = (Hy + band_Hy - 1u) / band_Hy;

        for (uint32_t bi = 0; bi < num_bands; ++bi) {
            uint32_t ly0 = bi * band_Hy;
            uint32_t ly1 = std::min(Hy, ly0 + band_Hy);
            uint32_t y0 = ly0 * 16u, y1 = ly1 * 16u;

            int out_y0 = std::clamp((int)y0 - (int)pad_t, 0, (int)orig_h);
            int out_y1 = std::clamp((int)y1 - (int)pad_t, out_y0, (int)orig_h);
            uint32_t band_orig_h = (uint32_t)(out_y1 - out_y0);
            if (band_orig_h == 0u) continue;

            if (prog) {
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "Reconstructing image (%u of %u)...", bi + 1u, num_bands);
                int32_t pm  = 650 + (int32_t)((330ull * bi) / num_bands);
                int32_t cap = 650 + (int32_t)((330ull * (bi + 1u)) / num_bands);
                if (!report_progress(pm, cap, lbl)) { err = "Cancelled by user"; return false; }
            }

            uint32_t top_lh = (ly0 > 0u) ? std::min(ly0, HALO_LY) : 0u;
            uint32_t bot_lh = (ly1 < Hy) ? std::min(Hy - ly1, HALO_LY) : 0u;
            uint32_t in_ly0 = ly0 - top_lh;
            uint32_t in_ly1 = ly1 + bot_lh;
            uint32_t bHy = in_ly1 - in_ly0;
            uint32_t bh3 = bHy * 2u, w3 = Wy * 2u;
            uint32_t bh2 = bh3 * 2u, w2 = w3 * 2u;
            uint32_t bh1 = bh2 * 2u, w1 = w2 * 2u;
            uint32_t bHp = bh1 * 2u;

            CUdeviceptr yh_ptr = y_hat_buf.ptr + (size_t)in_ly0 * Wy * 320u * 4u;
            if (!ensure_buf(buf_b_, (size_t)bh3 * w3 * 384u * 2u)) { err = "GPU_OOM: tiled g_s stage 1"; return false; }
            launch_deconv2x2_up_f16(yh_ptr, bHy, Wy, 384u, gs_u0_, buf_b_.ptr, false);
            for (size_t k = 0; k < gs_rbm_.size(); ++k) {
                if (oom_ || !launch_pconv_rb_f16(buf_b_, bh3, w3, gs_rbm_[k], prog)) {
                    cu_.cuStreamSynchronize(stream_main_);
                    err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: tiled g_s stage 1"; return false;
                }
            }

            if (!ensure_buf(buf_a_, (size_t)bh2 * w2 * 192u * 2u)) { err = "GPU_OOM: tiled g_s stage 2"; return false; }
            launch_deconv2x2_up_f16(buf_b_.ptr, bh3, w3, 192u, gs_u1_, buf_a_.ptr, true);
            if (oom_ || !launch_pconv_rb_f16(buf_a_, bh2, w2, gs_rb0_, prog) ||
                !launch_pconv_rb_f16(buf_a_, bh2, w2, gs_rb1_, prog)) {
                cu_.cuStreamSynchronize(stream_main_);
                err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: tiled g_s stage 2"; return false;
            }

            if (!ensure_buf(buf_b_, (size_t)bh1 * w1 * 96u * 2u)) { err = "GPU_OOM: tiled g_s stage 3"; return false; }
            launch_deconv2x2_up_f16(buf_a_.ptr, bh2, w2, 96u, gs_u2_, buf_b_.ptr, true);
            if (oom_ || !launch_pconv_rb_f16(buf_b_, bh1, w1, gs_rb2_, prog) ||
                !launch_pconv_rb_f16(buf_b_, bh1, w1, gs_rb3_, prog)) {
                cu_.cuStreamSynchronize(stream_main_);
                err = is_cancelled() ? "Cancelled by user" : "GPU_OOM: tiled g_s stage 3"; return false;
            }

            uint32_t band_pad_t = (uint32_t)((int)pad_t + out_y0 - (int)in_ly0 * 16);
            size_t out_bytes = (size_t)orig_w * band_orig_h * 4u;
            if (!ensure_buf(rgba_out_, out_bytes) || !ensure_pinned(pin_rgba_, out_bytes)) {
                err = "GPU_OOM: tiled output buffer"; return false;
            }
            void* args[] = { &buf_b_.ptr, &gs_cl_w_, &gs_cl_b_, &rgba_out_.ptr,
                             &bh1, &w1, &orig_w, &band_orig_h, &pad_l, &band_pad_t, &bgra_u };
            cu_.cuLaunchKernel(fn_deconv4_u8_f16_, (Wp + 15u) / 16u, (bHp + 7u) / 8u, 1, 128, 1, 1, 0, stream_main_, args, nullptr);
            cu_.cuMemcpyDtoHAsync(pin_rgba_.ptr, rgba_out_.ptr, out_bytes, stream_main_);
            cu_.cuStreamSynchronize(stream_main_);
            std::memcpy(out_rgba + (size_t)out_y0 * orig_w * 4u, pin_rgba_.ptr, out_bytes);
        }
        return true;
    }

    // ---- Top-Level ZERO-STALL CUDA Encode ----
    bool encode(const uint8_t* rgb, uint32_t w, uint32_t h, uint32_t stride,
                EncodedStreams& out, std::string& err) override {
        cu_.cuCtxSetCurrent(ctx_);
        StageProfiler prof("CUDA-TC-ENCODE");
        oom_ = false;

        const uint32_t p = 256u;
        uint32_t Hp = (h + p - 1u) / p * p;
        uint32_t Wp = (w + p - 1u) / p * p;
        uint32_t Hy = Hp / 16u, Wy = Wp / 16u;
        uint32_t H2 = Hy / 2u,  W2 = Wy / 2u;
        uint32_t H4 = Hy / 4u,  W4 = Wy / 4u;
        uint32_t Hz = H4,       Wz = W4;

        const uint64_t pad_px = (uint64_t)Hp * Wp;
        const bool huge_vram = (pad_px >= 24000000ull);
        const bool tiled_g   = (pad_px > 22000000ull) || force_tile_g_;
        auto release_buf = [&](CuBuf& b) {
            if (b.ptr) { cu_.cuMemFree(b.ptr); b.ptr = 0; b.bytes = 0; }
        };
        auto fail_oom = [&](const char* msg) -> bool {
            release_all_scratch();
            err = msg;
            return false;
        };
        if (force_oom_) return fail_oom("GPU_OOM: forced test");

        if (!huge_vram && !tiled_g) {
            size_t f16_h1_bytes = (size_t)Hp * Wp / 4u * 96u * 2u;
            size_t f16_n1_bytes = (size_t)Hp * Wp / 4u * 24u * 2u;
            if (!ensure_buf(buf_a_,  std::max(f16_h1_bytes / 2u, (size_t)Hy * Wy * 960u * 4u)) ||
                !ensure_buf(buf_b_,  f16_h1_bytes) ||
                !ensure_buf(tmp_n1_, std::max(f16_n1_bytes, (size_t)Hy * Wy * 80u * 4u)) ||
                !ensure_buf(tmp2_,   (size_t)65536u * 1920u * 4u) ||
                !ensure_buf(q_i8_,   (size_t)65536u * 960u) ||
                !ensure_buf(q_sc_,   (size_t)65536u * 4u) ||
                !ensure_buf(q_mn_,   (size_t)65536u * 4u)) {
                return fail_oom("GPU_OOM: encode scratch arenas");
            }
        } else {
            release_buf(buf_a_); release_buf(buf_b_); release_buf(tmp_n1_); release_buf(pack_buf_);
        }

        // 1. g_a & h_a on GPU (raw uint8 RGB upload -> zero CPU padding!)
        if (!report_progress(1, 135, "Analyzing image (1 of 4)...")) { err = "Cancelled by user"; return false; }
        if (!gpu_g_a(rgb, w, h, stride, Hp, Wp, err)) {
            if (err != "Cancelled by user" || huge_vram) release_all_scratch();
            return false;
        }
        if (prof.on) { cu_.cuStreamSynchronize(stream_main_); prof.mark("g_a"); }

        size_t z_elems = (size_t)Hz * Wz * 256u;
        if (!ensure_pinned(pin_z_, z_elems * sizeof(float))) return fail_oom("GPU_OOM: pinned z buffer");
        float* z_ptr = static_cast<float*>(pin_z_.ptr);
        gpu_h_a(Hy, Wy, z_ptr);
        if (oom_) return fail_oom("GPU_OOM: h_a");
        prof.mark("h_a+rb");
        if (huge_vram) {
            release_buf(rgb_in_); release_buf(tmp_n1_); release_buf(buf_b_); release_buf(pack_buf_);
        }
        if (!report_progress(350, 375, "Encoding hyperprior...")) {
            if (huge_vram) release_all_scratch();
            err = "Cancelled by user"; return false;
        }

        // 2. rANS encode z (tiny, ~0.3 ms; persistent zero-alloc encoder!)
        enc_z_.clear();
        enc_z_.reserve(z_elems);
        for (uint32_t m = 0; m < Hz * Wz; ++m) {
            for (int32_t c = 0; c < 256; ++c) {
                int32_t q = round_even_i32(z_ptr[(size_t)m * 256u + c] - m_.means_hyper[c]);
                enc_z_.encode_symbol(q, c, m_.cdf_z);
                z_ptr[(size_t)m * 256u + c] = (float)q + m_.means_hyper[c];
            }
        }
        out.z_stream = enc_z_.flush(m_.cdf_z);
        out.shape_h = Hz; out.shape_w = Wz; out.pad_h = Hp; out.pad_w = Wp;
        prof.mark("z_rans");

        // 3. h_s(z_hat) on GPU (keeps common_g_ on GPU — zero full-tensor readback!)
        gpu_h_s(z_ptr, Hz, Wz);
        if (oom_) return fail_oom("GPU_OOM: h_s");
        if (prof.on) { cu_.cuStreamSynchronize(stream_main_); prof.mark("h_s"); }
        if (!report_progress(375, 430, "Encoding coarse context...")) {
            if (huge_vram) release_all_scratch(); else cu_.cuStreamSynchronize(stream_main_);
            err = "Cancelled by user"; return false;
        }

        // 4. Allocate GPU HPCM working buffers + flat pinned (yq, sidx) stream
        size_t total_syms = (size_t)Hy * Wy * 320u;
        if (!ensure_buf(y_s2_g_,     (size_t)H2 * W2 * 320u * 4u) ||
            !ensure_buf(y_s1_g_,     (size_t)H4 * W4 * 320u * 4u) ||
            !ensure_buf(ctx_next_g_, (size_t)Hy * Wy * 640u * 4u) ||
            !ensure_buf(ctx_out_g_,  (size_t)Hy * Wy * 640u * 4u) ||
            !ensure_buf(ctx_new_g_,  (size_t)Hy * Wy * 640u * 4u) ||
            !ensure_buf(yhat_s1_g_,  (size_t)H4 * W4 * 320u * 4u) ||
            !ensure_buf(yhat_s2_g_,  (size_t)H2 * W2 * 320u * 4u) ||
            !ensure_buf(yhat_g_,     (size_t)Hy * Wy * 320u * 4u) ||
            !ensure_buf(buf_a_,      (size_t)Hy * Wy * 960u * 4u) ||
            !ensure_buf(enc_yq_g_,   total_syms * sizeof(int16_t)) ||
            !ensure_buf(enc_sidx_g_, total_syms * sizeof(uint8_t)) ||
            !ensure_pinned(pin_yq_,   total_syms * sizeof(int16_t)) ||
            !ensure_pinned(pin_sidx_, total_syms * sizeof(uint8_t))) {
            return fail_oom("GPU_OOM: HPCM context buffers");
        }

        // Extract Y_s1, Y_s2 & CtxS1 directly on GPU!
        {
            uint32_t t1 = H4 * W4 * 160u;
            void* a1[] = { &common_g_.ptr, &ctx_next_g_.ptr, &Hy, &Wy };
            cu_.cuLaunchKernel(fn_extract_s1_, (t1 + 255u) / 256u, 1, 1, 256, 1, 1, 0, stream_main_, a1, nullptr);
            uint32_t t2 = H2 * W2 * 80u;
            void* a2[] = { &y_gpu_.ptr, &y_s2_g_.ptr, &y_s1_g_.ptr, &Hy, &Wy };
            cu_.cuLaunchKernel(fn_extract_y_, (t2 + 255u) / 256u, 1, 1, 256, 1, 1, 0, stream_main_, a2, nullptr);
            cu_.cuMemsetD8Async(yhat_s1_g_.ptr, 0, (size_t)H4 * W4 * 320u * 4u, stream_main_);
        }

        size_t step_off[11], step_cnt[11];
        size_t cur_off = 0;
        int pass_idx = 0;
        auto emit_enc_step = [&](CUdeviceptr ctx_ptr, CUdeviceptr y_cur, CUdeviceptr yh_cur,
                                 uint32_t H, uint32_t W, uint32_t mode, uint32_t step) {
            uint32_t activeC = (mode == 0u) ? 160u : ((mode == 1u) ? 80u : 40u);
            uint32_t cnt = H * W * activeC;
            CUdeviceptr dst_yq = enc_yq_g_.ptr + cur_off * sizeof(int16_t);
            CUdeviceptr dst_si = enc_sidx_g_.ptr + cur_off * sizeof(uint8_t);
            void* args[] = { &ctx_ptr, &y_cur, &yh_cur, &scale_tbl_, &dst_yq, &dst_si, &H, &W, &mode, &step };
            cu_.cuLaunchKernel(fn_enc_step_, (cnt + 255u) / 256u, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
            step_off[pass_idx] = cur_off;
            step_cnt[pass_idx] = cnt;
            cu_.cuEventRecord(ev_sidx_ready_, stream_main_);
            cu_.cuStreamWaitEvent(stream_xfer_, ev_sidx_ready_, 0);
            cu_.cuMemcpyDtoHAsync(static_cast<int16_t*>(pin_yq_.ptr) + cur_off, dst_yq, cnt * sizeof(int16_t), stream_xfer_);
            cu_.cuMemcpyDtoHAsync(static_cast<uint8_t*>(pin_sidx_.ptr) + cur_off, dst_si, cnt * sizeof(uint8_t), stream_xfer_);
            cu_.cuEventRecord(ev_enc_[pass_idx], stream_xfer_);
            cur_off += cnt;
            ++pass_idx;
        };

        // Scale 1 (2 steps) + s1->s2 + Scale 2 (3 steps) + s2->s3 (passes 0..4)
        emit_enc_step(ctx_next_g_.ptr, y_s1_g_.ptr, yhat_s1_g_.ptr, H4, W4, 0u, 0u);
        launch_adaptor(ctx_next_g_, yhat_s1_g_, H4 * W4, adp_s1_[0], buf_a_);
        launch_spatial_prior(buf_a_, H4, W4, sp12_b1_, sp12_b2_, sp12_out_, adapt_[0], ctx_out_g_);
        launch_cross_attn(ctx_out_g_, ctx_next_g_, H4, W4, attn_s1_, ctx_new_g_);
        emit_enc_step(ctx_out_g_.ptr, y_s1_g_.ptr, yhat_s1_g_.ptr, H4, W4, 0u, 1u);
        if (prof.on) { cu_.cuStreamSynchronize(stream_main_); prof.mark("s1_gpu"); }

        {
            uint32_t t = H2 * W2 * 80u;
            void* a[] = { &ctx_new_g_.ptr, &yhat_s1_g_.ptr, &common_g_.ptr, &ctx_out_g_.ptr, &yhat_s2_g_.ptr, &Hy, &Wy };
            cu_.cuLaunchKernel(fn_trans_12_, (t + 255u) / 256u, 1, 1, 256, 1, 1, 0, stream_main_, a, nullptr);
            launch_qlinear(ctx_out_g_.ptr, H2 * W2, ctx0_, ctx_next_g_.ptr);
        }

        for (uint32_t step = 0; step < 3u; ++step) {
            launch_adaptor(ctx_next_g_, yhat_s2_g_, H2 * W2, adp_s2_[step], buf_a_);
            launch_spatial_prior(buf_a_, H2, W2, sp12_b1_, sp12_b2_, sp12_out_, adapt_[step + 1], ctx_out_g_);
            launch_cross_attn(ctx_out_g_, ctx_next_g_, H2, W2, attn_s2_, ctx_new_g_);
            std::swap(ctx_next_g_, ctx_new_g_);
            emit_enc_step(ctx_out_g_.ptr, y_s2_g_.ptr, yhat_s2_g_.ptr, H2, W2, 1u, step);
        }
        if (prof.on) { cu_.cuStreamSynchronize(stream_main_); prof.mark("s2_gpu+trans"); }

        {
            uint32_t t = Hy * Wy * 80u;
            void* a[] = { &ctx_next_g_.ptr, &yhat_s2_g_.ptr, &common_g_.ptr, &ctx_out_g_.ptr, &yhat_g_.ptr, &Hy, &Wy };
            cu_.cuLaunchKernel(fn_trans_23_, (t + 255u) / 256u, 1, 1, 256, 1, 1, 0, stream_main_, a, nullptr);
            launch_qlinear(ctx_out_g_.ptr, Hy * Wy, ctx1_, ctx_next_g_.ptr);
        }
        if (prof.on) { cu_.cuStreamSynchronize(stream_main_); prof.mark("s2->s3_gpu"); }

        auto launch_s3_step = [&](uint32_t step) {
            launch_adaptor(ctx_next_g_, yhat_g_, Hy * Wy, adp_s3_[step], buf_a_);
            launch_spatial_prior(buf_a_, Hy, Wy, sp3_b1_, sp3_b2_, sp3_out_, adapt_[step + 4], ctx_out_g_);
            if (prof.on) { cu_.cuStreamSynchronize(stream_main_); prof.mark("s3_sp_gpu"); }
            if (step < 5u) {
                launch_cross_attn(ctx_out_g_, ctx_next_g_, Hy, Wy, attn_s3_, ctx_new_g_);
                std::swap(ctx_next_g_, ctx_new_g_);
                if (prof.on) { cu_.cuStreamSynchronize(stream_main_); prof.mark("s3_attn_gpu"); }
            }
            emit_enc_step(ctx_out_g_.ptr, y_gpu_.ptr, yhat_g_.ptr, Hy, Wy, 2u, step);
        };

        enc_y_.clear();
        enc_y_.reserve(total_syms);
        const int16_t* h_yq   = static_cast<const int16_t*>(pin_yq_.ptr);
        const uint8_t* h_sidx = static_cast<const uint8_t*>(pin_sidx_.ptr);
        auto rans_encode_pass = [&](int p_i) {
            const int16_t* yq_p = h_yq + step_off[p_i];
            const uint8_t* si_p = h_sidx + step_off[p_i];
            size_t cnt = step_cnt[p_i];
            for (size_t i = 0; i < cnt; ++i) {
                enc_y_.encode_symbol((int32_t)yq_p[i], (int32_t)si_p[i], m_.cdf_y);
            }
        };

        // Pipelined 1-step-ahead Scale 3: 100% GPU<->CPU overlap AND strictly 1 step in flight for instant Cancel!
        if (oom_) return fail_oom("GPU_OOM: HPCM s1/s2");
        if (has_progress_cb()) {
            // Wait for s1+s2 completion before starting s3 so cancel & timestamps are strictly accurate
            for (int p_i = 0; p_i < 5; ++p_i) {
                cu_.cuEventSynchronize(ev_enc_[p_i]);
                rans_encode_pass(p_i);
            }
            if (!report_progress(430, 525, "Encoding context (1 of 6)...")) {
                if (huge_vram) release_all_scratch(); else { cu_.cuStreamSynchronize(stream_main_); cu_.cuStreamSynchronize(stream_xfer_); }
                err = "Cancelled by user"; return false;
            }
            launch_s3_step(0u);
            if (oom_) return fail_oom("GPU_OOM: HPCM s3 encode");
            static constexpr const char* kCuEncNext[6] = {
                "Encoding context (2 of 6)...", "Encoding context (3 of 6)...",
                "Encoding context (4 of 6)...", "Encoding context (5 of 6)...",
                "Encoding context (6 of 6)...", "Finalizing bitstream..."
            };
            static constexpr int32_t kCuEncPm[6]  = { 525, 620, 715, 810, 905, 975 };
            static constexpr int32_t kCuEncCap[6] = { 620, 715, 810, 905, 975, 995 };
            for (uint32_t step = 0; step < 6u; ++step) {
                cu_.cuEventSynchronize(ev_enc_[5 + step]); // GPU just finished `step` -> 0 steps in flight!
                if (!report_progress(kCuEncPm[step], kCuEncCap[step], kCuEncNext[step])) {
                    if (huge_vram) release_all_scratch(); else { cu_.cuStreamSynchronize(stream_main_); cu_.cuStreamSynchronize(stream_xfer_); }
                    err = "Cancelled by user"; return false;
                }
                if (step + 1u < 6u) {
                    launch_s3_step(step + 1u); // Kick off next step immediately
                    if (oom_) return fail_oom("GPU_OOM: HPCM s3 encode");
                }
                rans_encode_pass(5 + (int)step);               // Overlapped with next GPU step!
            }
        } else {
            // Benchmark/CLI path: zero-sync back-to-back queueing
            for (uint32_t step = 0; step < 6u; ++step) {
                launch_s3_step(step);
                if (oom_) return fail_oom("GPU_OOM: HPCM s3 encode");
            }
            for (int p_i = 0; p_i < 11; ++p_i) {
                cu_.cuEventSynchronize(ev_enc_[p_i]);
                rans_encode_pass(p_i);
            }
        }
        prof.mark("y_rans_overlap");
        out.y_stream = enc_y_.flush(m_.cdf_y);
        if (huge_vram) {
            release_all_scratch();
        }
        prof.mark("y_rans_flush");
        prof.dump();
        return true;
    }

    // ---- Top-Level OVERLAPPED CUDA Decode ----
    bool decode(const uint8_t* z_data, size_t z_len,
                const uint8_t* y_data, size_t y_len,
                uint32_t orig_w, uint32_t orig_h,
                uint32_t shape_w, uint32_t shape_h,
                bool output_bgra,
                std::vector<uint8_t>& out_rgba, std::string& err) override {
        cu_.cuCtxSetCurrent(ctx_);
        StageProfiler prof("CUDA-TC-DECODE");
        oom_ = false;

        uint32_t Hz = shape_h, Wz = shape_w;
        uint32_t Hy = Hz * 4u, Wy = Wz * 4u;
        uint32_t H2 = Hy / 2u, W2 = Wy / 2u;
        uint32_t H4 = Hz,      W4 = Wz;

        uint32_t Hp = Hy * 16u, Wp = Wy * 16u;
        const uint64_t pad_px = (uint64_t)Hp * Wp;
        const bool huge_vram = (pad_px >= 24000000ull);
        const bool tiled_g   = (pad_px > 22000000ull) || force_tile_g_;
        auto release_buf = [&](CuBuf& b) {
            if (b.ptr) { cu_.cuMemFree(b.ptr); b.ptr = 0; b.bytes = 0; }
        };
        auto fail_oom = [&](const char* msg) -> bool {
            release_all_scratch();
            err = msg;
            return false;
        };
        if (force_oom_) return fail_oom("GPU_OOM: forced test");

        if (huge_vram || tiled_g) {
            release_buf(buf_b_); release_buf(tmp_n1_); release_buf(pack_buf_);
            release_buf(rgb_in_); release_buf(rgba_out_);
        } else {
            size_t f16_h1_bytes = (size_t)Hp * Wp / 4u * 96u * 2u;
            size_t f16_n1_bytes = (size_t)Hp * Wp / 4u * 24u * 2u;
            if (!ensure_buf(buf_a_,  std::max(f16_h1_bytes / 2u, (size_t)Hy * Wy * 960u * 4u)) ||
                !ensure_buf(buf_b_,  f16_h1_bytes) ||
                !ensure_buf(tmp_n1_, std::max(f16_n1_bytes, (size_t)Hy * Wy * 80u * 4u)) ||
                !ensure_buf(tmp2_,   (size_t)65536u * 1920u * 4u) ||
                !ensure_buf(q_i8_,   (size_t)65536u * 960u) ||
                !ensure_buf(q_sc_,   (size_t)65536u * 4u) ||
                !ensure_buf(q_mn_,   (size_t)65536u * 4u)) {
                return fail_oom("GPU_OOM: decode scratch arenas");
            }
        }

        // 1. rANS decode z -> pinned host buffer
        if (!report_progress(1, 20, "Decoding hyperprior...")) { err = "Cancelled by user"; return false; }
        size_t z_elems = (size_t)Hz * Wz * 256u;
        if (!ensure_pinned(pin_z_, z_elems * sizeof(float))) return fail_oom("GPU_OOM: pinned z buffer");
        float* z_ptr = static_cast<float*>(pin_z_.ptr);
        FastRansDecoder dec_z;
        dec_z.set_stream(z_data, z_len);
        for (uint32_t m = 0; m < Hz * Wz; ++m) {
            for (int32_t c = 0; c < 256; ++c) {
                int32_t q = dec_z.decode_symbol(c, m_.cdf_z);
                z_ptr[(size_t)m * 256u + c] = (float)q + m_.means_hyper[c];
            }
        }
        prof.mark("z_rans");

        // 2. h_s(z_hat) + extract CtxS1 on GPU
        gpu_h_s(z_ptr, Hz, Wz);
        if (oom_) return fail_oom("GPU_OOM: h_s");
        if (prof.on) { cu_.cuStreamSynchronize(stream_main_); prof.mark("h_s"); }
        if (has_progress_cb()) {
            cu_.cuStreamSynchronize(stream_main_);
            if (!report_progress(20, 70, "Decoding coarse context...")) {
                if (huge_vram) release_all_scratch();
                err = "Cancelled by user"; return false;
            }
        }

        size_t max_step_syms = (size_t)Hy * Wy * 40u;
        if (!ensure_buf(ctx_next_g_, (size_t)Hy * Wy * 640u * 4u) ||
            !ensure_buf(ctx_out_g_,  (size_t)Hy * Wy * 640u * 4u) ||
            !ensure_buf(ctx_new_g_,  (size_t)Hy * Wy * 640u * 4u) ||
            !ensure_buf(yhat_s1_g_,  (size_t)H4 * W4 * 320u * 4u) ||
            !ensure_buf(yhat_s2_g_,  (size_t)H2 * W2 * 320u * 4u) ||
            !ensure_buf(yhat_g_,     (size_t)Hy * Wy * 320u * 4u) ||
            !ensure_buf(buf_a_,      (size_t)Hy * Wy * 960u * 4u) ||
            !ensure_buf(dec_sidx_g_, max_step_syms * sizeof(uint8_t)) ||
            !ensure_buf(dec_yq_g_,   max_step_syms * sizeof(int16_t)) ||
            !ensure_pinned(pin_sidx_, max_step_syms * sizeof(uint8_t)) ||
            !ensure_pinned(pin_yq_,   max_step_syms * sizeof(int16_t))) {
            return fail_oom("GPU_OOM: HPCM decode buffers");
        }

        uint8_t* h_sidx = static_cast<uint8_t*>(pin_sidx_.ptr);
        int16_t* h_yq   = static_cast<int16_t*>(pin_yq_.ptr);

        FastRansDecoder dec_y;
        dec_y.set_stream(y_data, y_len);

        auto kickoff_sidx_readback = [&](CUdeviceptr ctx_ptr, uint32_t H, uint32_t W, uint32_t mode, uint32_t step) -> size_t {
            uint32_t activeC = (mode == 0u) ? 160u : ((mode == 1u) ? 80u : 40u);
            uint32_t cnt = H * W * activeC;
            void* args[] = { &ctx_ptr, &scale_tbl_, &dec_sidx_g_.ptr, &H, &W, &mode, &step };
            cu_.cuLaunchKernel(fn_gather_sidx_, (cnt + 255u) / 256u, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
            cu_.cuEventRecord(ev_sidx_ready_, stream_main_);
            cu_.cuStreamWaitEvent(stream_xfer_, ev_sidx_ready_, 0);
            cu_.cuMemcpyDtoHAsync(h_sidx, dec_sidx_g_.ptr, cnt * sizeof(uint8_t), stream_xfer_);
            cu_.cuEventRecord(ev_sidx_copied_, stream_xfer_);
            return cnt;
        };

        auto finish_rans_and_scatter = [&](size_t cnt, CUdeviceptr ctx_ptr, CUdeviceptr yh_ptr,
                                           uint32_t H, uint32_t W, uint32_t mode, uint32_t step) {
            cu_.cuEventSynchronize(ev_sidx_copied_);
            for (size_t i = 0; i < cnt; ++i) {
                h_yq[i] = (int16_t)dec_y.decode_symbol((int32_t)h_sidx[i], m_.cdf_y);
            }
            cu_.cuMemcpyHtoDAsync(dec_yq_g_.ptr, h_yq, cnt * sizeof(int16_t), stream_xfer_);
            cu_.cuEventRecord(ev_yq_copied_, stream_xfer_);
            cu_.cuStreamWaitEvent(stream_main_, ev_yq_copied_, 0);
            void* args[] = { &dec_yq_g_.ptr, &ctx_ptr, &yh_ptr, &H, &W, &mode, &step };
            cu_.cuLaunchKernel(fn_scatter_yq_, ((uint32_t)cnt + 255u) / 256u, 1, 1, 256, 1, 1, 0, stream_main_, args, nullptr);
        };

        // --- Scale 1 (step 0 & step 1) ---
        {
            uint32_t t1 = H4 * W4 * 160u;
            void* a1[] = { &common_g_.ptr, &ctx_next_g_.ptr, &Hy, &Wy };
            cu_.cuLaunchKernel(fn_extract_s1_, (t1 + 255u) / 256u, 1, 1, 256, 1, 1, 0, stream_main_, a1, nullptr);
            cu_.cuMemsetD8Async(yhat_s1_g_.ptr, 0, (size_t)H4 * W4 * 320u * 4u, stream_main_);
        }
        size_t cnt0 = kickoff_sidx_readback(ctx_next_g_.ptr, H4, W4, 0u, 0u);
        finish_rans_and_scatter(cnt0, ctx_next_g_.ptr, yhat_s1_g_.ptr, H4, W4, 0u, 0u);

        launch_adaptor(ctx_next_g_, yhat_s1_g_, H4 * W4, adp_s1_[0], buf_a_);
        launch_spatial_prior(buf_a_, H4, W4, sp12_b1_, sp12_b2_, sp12_out_, adapt_[0], ctx_out_g_);
        size_t cnt1 = kickoff_sidx_readback(ctx_out_g_.ptr, H4, W4, 0u, 1u);
        launch_cross_attn(ctx_out_g_, ctx_next_g_, H4, W4, attn_s1_, ctx_new_g_);
        finish_rans_and_scatter(cnt1, ctx_out_g_.ptr, yhat_s1_g_.ptr, H4, W4, 0u, 1u);

        // --- Transition s1 -> s2 ---
        {
            uint32_t t = H2 * W2 * 80u;
            void* a[] = { &ctx_new_g_.ptr, &yhat_s1_g_.ptr, &common_g_.ptr, &ctx_out_g_.ptr, &yhat_s2_g_.ptr, &Hy, &Wy };
            cu_.cuLaunchKernel(fn_trans_12_, (t + 255u) / 256u, 1, 1, 256, 1, 1, 0, stream_main_, a, nullptr);
            launch_qlinear(ctx_out_g_.ptr, H2 * W2, ctx0_, ctx_next_g_.ptr);
        }

        // --- Scale 2 ---
        for (uint32_t step = 0; step < 3u; ++step) {
            if (is_cancelled()) {
                cu_.cuStreamSynchronize(stream_main_); cu_.cuStreamSynchronize(stream_xfer_);
                err = "Cancelled by user"; return false;
            }
            launch_adaptor(ctx_next_g_, yhat_s2_g_, H2 * W2, adp_s2_[step], buf_a_);
            launch_spatial_prior(buf_a_, H2, W2, sp12_b1_, sp12_b2_, sp12_out_, adapt_[step + 1], ctx_out_g_);
            size_t cnt = kickoff_sidx_readback(ctx_out_g_.ptr, H2, W2, 1u, step);
            launch_cross_attn(ctx_out_g_, ctx_next_g_, H2, W2, attn_s2_, ctx_new_g_);
            std::swap(ctx_next_g_, ctx_new_g_);
            finish_rans_and_scatter(cnt, ctx_out_g_.ptr, yhat_s2_g_.ptr, H2, W2, 1u, step);
        }

        // --- Transition s2 -> s3 ---
        {
            uint32_t t = Hy * Wy * 80u;
            void* a[] = { &ctx_next_g_.ptr, &yhat_s2_g_.ptr, &common_g_.ptr, &ctx_out_g_.ptr, &yhat_g_.ptr, &Hy, &Wy };
            cu_.cuLaunchKernel(fn_trans_23_, (t + 255u) / 256u, 1, 1, 256, 1, 1, 0, stream_main_, a, nullptr);
            launch_qlinear(ctx_out_g_.ptr, Hy * Wy, ctx1_, ctx_next_g_.ptr);
        }
        if (prof.on) { cu_.cuStreamSynchronize(stream_main_); prof.mark("s1+s2+trans"); }

        // --- Scale 3 (6 steps, overlapping cross_attn_s3 with CPU rANS decode!) ---
        if (oom_) return fail_oom("GPU_OOM: HPCM s1/s2 decode");
        if (!report_progress(70, 170, "Decoding context (1 of 6)...")) {
            if (huge_vram) release_all_scratch(); else { cu_.cuStreamSynchronize(stream_main_); cu_.cuStreamSynchronize(stream_xfer_); }
            err = "Cancelled by user"; return false;
        }
        static constexpr const char* kCuDecSteps[6] = {
            "Decoding context (2 of 6)...", "Decoding context (3 of 6)...",
            "Decoding context (4 of 6)...", "Decoding context (5 of 6)...",
            "Decoding context (6 of 6)...", "Reconstructing image (1 of 4)..."
        };
        static constexpr int32_t kCuDecPm[6]  = { 170, 270, 370, 470, 570, 650 };
        static constexpr int32_t kCuDecCap[6] = { 270, 370, 470, 570, 650, 705 };
        for (uint32_t step = 0; step < 6u; ++step) {
            launch_adaptor(ctx_next_g_, yhat_g_, Hy * Wy, adp_s3_[step], buf_a_);
            launch_spatial_prior(buf_a_, Hy, Wy, sp3_b1_, sp3_b2_, sp3_out_, adapt_[step + 4], ctx_out_g_);
            if (oom_) return fail_oom("GPU_OOM: HPCM s3 decode");
            if (prof.on) { cu_.cuStreamSynchronize(stream_main_); prof.mark("s3_sp_gpu"); }

            size_t cnt = kickoff_sidx_readback(ctx_out_g_.ptr, Hy, Wy, 2u, step);
            if (step < 5u) {
                launch_cross_attn(ctx_out_g_, ctx_next_g_, Hy, Wy, attn_s3_, ctx_new_g_);
                std::swap(ctx_next_g_, ctx_new_g_);
            }
            if (oom_) return fail_oom("GPU_OOM: HPCM s3 attn");
            finish_rans_and_scatter(cnt, ctx_out_g_.ptr, yhat_g_.ptr, Hy, Wy, 2u, step);
            if (prof.on) { cu_.cuStreamSynchronize(stream_main_); prof.mark("s3_attn+rans_ovl"); }
            if (!report_progress(kCuDecPm[step], kCuDecCap[step], kCuDecSteps[step])) {
                if (huge_vram) release_all_scratch(); else { cu_.cuStreamSynchronize(stream_main_); cu_.cuStreamSynchronize(stream_xfer_); }
                err = "Cancelled by user"; return false;
            }
        }

        // 3. g_s + fused deconv4x4_up + crop + RGBA8/BGRA8 pack on GPU!
        if (huge_vram) {
            cu_.cuStreamSynchronize(stream_main_);
            release_buf(common_g_); release_buf(ctx_next_g_); release_buf(ctx_out_g_); release_buf(ctx_new_g_);
            release_buf(yhat_s1_g_); release_buf(yhat_s2_g_); release_buf(tmp2_); release_buf(q_i8_);
            release_buf(dec_sidx_g_); release_buf(dec_yq_g_); release_buf(attn_q_); release_buf(attn_k_);
        }
        out_rgba.resize((size_t)orig_w * orig_h * 4u);
        if (!gpu_g_s_to_u8(yhat_g_, Hy, Wy, orig_w, orig_h, output_bgra, out_rgba.data(), err)) {
            if (err != "Cancelled by user" || huge_vram) release_all_scratch();
            return false;
        }
        if (huge_vram) {
            release_all_scratch();
        }
        report_progress(980, 995, "Saving decoded image...");
        prof.mark("g_s+u8_rb");
        prof.dump();
        return true;
    }

private:
    const HpcmModel& m_;
    CudaDriverApi cu_;
    std::string dev_name_;
    int cc_ = 0;
    bool force_tile_g_ = false, force_oom_ = false, oom_ = false;
    CUcontext ctx_ = nullptr;
    CUmodule mod_common_ = nullptr, mod_gemm_ = nullptr;
    CUstream stream_main_ = nullptr, stream_xfer_ = nullptr;
    CUevent ev_sidx_ready_ = nullptr, ev_sidx_copied_ = nullptr, ev_yq_copied_ = nullptr;
    CUevent ev_enc_[11] = {};

    CUfunction fn_gemm128_ = nullptr, fn_gemm64_ = nullptr;
    CUfunction fn_quant_warp_ = nullptr, fn_quant_block_ = nullptr;
    CUfunction fn_im2col_q_ = nullptr, fn_merge_q_ = nullptr;
    CUfunction fn_pack2_q_ = nullptr, fn_unpack2_ = nullptr;
    CUfunction fn_cat960_q_ = nullptr, fn_dw960_q_ = nullptr;
    CUfunction fn_conv4_u8_f16_ = nullptr, fn_quant_f16_w_ = nullptr, fn_quant_f16_b_ = nullptr;
    CUfunction fn_im2col_q_f16_ = nullptr, fn_merge_q_f16_ = nullptr;
    CUfunction fn_pack2_q_f16_ = nullptr, fn_unpack2_f16_ = nullptr, fn_deconv4_u8_f16_ = nullptr;
    CUfunction fn_attn_ = nullptr;
    CUfunction fn_extract_s1_ = nullptr, fn_extract_y_ = nullptr;
    CUfunction fn_trans_12_ = nullptr, fn_trans_23_ = nullptr;
    CUfunction fn_enc_step_ = nullptr, fn_gather_sidx_ = nullptr, fn_scatter_yq_ = nullptr;

    // Weights
    CuBuf weight_buf_;
    CUdeviceptr ga_c0_w_ = 0, ga_c0_b_ = 0, gs_cl_w_ = 0, gs_cl_b_ = 0, scale_tbl_ = 0;
    CUdeviceptr adapt_[10] = {};
    CuPConvRB ga_rb0_, ga_rb1_, ga_rb2_, ga_rb3_;
    std::vector<CuPConvRB> ga_rbm_;
    CuQLinear ga_d1_, ga_d2_, ga_d3_;
    CuQLinear gs_u0_, gs_u1_, gs_u2_;
    std::vector<CuPConvRB> gs_rbm_;
    CuPConvRB gs_rb0_, gs_rb1_, gs_rb2_, gs_rb3_;
    CuPConvRB ha_rb0_, ha_rb1_, ha_rb2_, ha_rb3_;
    CuQLinear ha_d1_, ha_d2_;
    CuQLinear hs_u0_, hs_u1_;
    CuPConvRB hs_rb0_, hs_rb1_, hs_rb2_, hs_rb3_;
    std::vector<CuDWConvRB> sp12_b1_, sp12_b2_, sp3_b1_, sp3_b2_;
    CuQLinear sp12_out_, sp3_out_;
    CuQLinear adp_s1_[1], adp_s2_[3], adp_s3_[6];
    CuCrossAttn attn_s1_, attn_s2_, attn_s3_;
    CuQLinear ctx0_, ctx1_;

    // Reusable VRAM & Pinned Host Arenas
    CuBuf q_i8_, q_sc_, q_mn_, tmp_n1_, tmp2_, pack_buf_;
    CuBuf buf_a_, buf_b_, rgb_in_, rgba_out_;
    CuBuf y_gpu_, y_s2_g_, y_s1_g_, common_g_;
    CuBuf attn_q_, attn_k_, attn_v_, attn_o_;
    CuBuf ctx_next_g_, ctx_out_g_, ctx_new_g_, yhat_g_, yhat_s1_g_, yhat_s2_g_;
    CuBuf enc_yq_g_, enc_sidx_g_, dec_sidx_g_, dec_yq_g_;
    CuPinned pin_rgb_, pin_rgba_, pin_z_, pin_yq_, pin_sidx_;
    FastRansEncoder enc_z_, enc_y_;
};

} // namespace

std::unique_ptr<HpcmBackend> create_gpu_cuda_backend(const HpcmModel& model, std::string& err) {
    auto b = std::make_unique<HpcmGpuCudaBackend>(model);
    if (!b->init(err)) return nullptr;
    return b;
}

} // namespace hpcm
