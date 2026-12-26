#define NOMINMAX
#include "../include/hpcm_engine.h"
#include "../include/hpcm_wic_io.h"
#include "hpcm_cpu_isa.h"
#include <windows.h>
#include <algorithm>
#include <cstring>

namespace hpcm {

HpcmModel::~HpcmModel() {
    if (mapped_) { UnmapViewOfFile(mapped_); mapped_ = nullptr; }
    if (hMap_)   { CloseHandle((HANDLE)hMap_); hMap_ = nullptr; }
    if (hFile_)  { CloseHandle((HANDLE)hFile_); hFile_ = nullptr; }
}

const HpcmModel::TensorView* HpcmModel::find_tensor(const std::string& name, std::string& err) const {
    auto it = index_.find(name);
    if (it == index_.end()) {
        err = "Missing tensor in .hpcmq: " + name;
        return nullptr;
    }
    return &it->second;
}

static void pack_B4_cpu(const int8_t* B, QLinearWeights& dst, int32_t N, int32_t K, bool use_64) {
    int32_t step  = use_64 ? 64 : 32;
    int32_t N_pad = (N + 3) & ~3;
    int32_t K_cpu = (K + step - 1) & ~(step - 1);
    dst.K_cpu = K_cpu;
    size_t bytes = (size_t)N_pad * K_cpu;
    dst.w_packed_cpu.assign(bytes + 64u, 0);
    uintptr_t raw = reinterpret_cast<uintptr_t>(dst.w_packed_cpu.data());
    uintptr_t aln = (raw + 63u) & ~uintptr_t(63u);
    int8_t* base = reinterpret_cast<int8_t*>(aln);
    dst.w_packed_ptr = base;

    for (int32_t n = 0; n < N; n += 4) {
        int32_t nb = std::min(4, N - n);
        int8_t* out = base + (size_t)n * K_cpu;
        for (int32_t k = 0; k < K_cpu; k += step) {
            int32_t copy_k = std::min(step, std::max(0, K - k));
            for (int32_t i = 0; i < nb; ++i) {
                if (copy_k > 0) std::memcpy(out + i * step, B + (size_t)(n + i) * K + k, (size_t)copy_k);
            }
            out += 4 * step;
        }
    }
}

bool HpcmModel::load_qlinear(const std::string& prefix, QLinearWeights& dst, bool pack_cpu, std::string& err) {
    auto* tw  = find_tensor(prefix + ".w", err);  if (!tw)  return false;
    auto* ts  = find_tensor(prefix + ".s", err);  if (!ts)  return false;
    auto* tws = find_tensor(prefix + ".ws", err); if (!tws) return false;
    auto* tb  = find_tensor(prefix + ".b", err);  if (!tb)  return false;

    dst.N = (int32_t)tw->shape[0];
    dst.K = (int32_t)tw->shape[1];
    dst.K_cpu = dst.K;
    dst.w_raw  = reinterpret_cast<const int8_t*>(tw->ptr);
    dst.scale  = reinterpret_cast<const float*>(ts->ptr);
    dst.wsum_s = reinterpret_cast<const float*>(tws->ptr);
    dst.bias   = reinterpret_cast<const float*>(tb->ptr);

    int32_t N_pad = (dst.N + 3) & ~3;
    dst.w_sum_i32.assign(N_pad, 0);
    for (int32_t n = 0; n < dst.N; ++n) {
        const int8_t* row = dst.w_raw + (size_t)n * dst.K;
        int32_t sum = 0;
        for (int32_t k = 0; k < dst.K; ++k) sum += (int32_t)row[k];
        dst.w_sum_i32[n] = sum;
    }
    if (pack_cpu) {
        bool use_64 = (detect_cpu_isa() == CpuIsa::AVX512_VNNI);
        pack_B4_cpu(dst.w_raw, dst, dst.N, dst.K, use_64);
    }
    return true;
}

bool HpcmModel::load_pconv_rb(const std::string& prefix, int32_t C, PConvRBWeights& dst, bool pack_cpu, std::string& err) {
    dst.C = C;
    dst.N1 = C / 4;
    if (!load_qlinear(prefix + ".pconv", dst.pconv, pack_cpu, err)) return false;
    if (!load_qlinear(prefix + ".c1",    dst.c1,    pack_cpu, err)) return false;
    if (!load_qlinear(prefix + ".c2",    dst.c2,    pack_cpu, err)) return false;
    return true;
}

bool HpcmModel::load_dwconv_rb(const std::string& prefix, int32_t C, DWConvRBWeights& dst, bool pack_cpu, std::string& err) {
    dst.C = C;
    auto* tw = find_tensor(prefix + ".dw.w", err); if (!tw) return false;
    auto* tb = find_tensor(prefix + ".dw.b", err); if (!tb) return false;
    dst.dw_w = reinterpret_cast<const float*>(tw->ptr);
    dst.dw_b = reinterpret_cast<const float*>(tb->ptr);
    if (!load_qlinear(prefix + ".c1", dst.c1, pack_cpu, err)) return false;
    if (!load_qlinear(prefix + ".c2", dst.c2, pack_cpu, err)) return false;
    return true;
}

bool HpcmModel::load(const std::string& path, bool prepare_cpu_pack, std::string& err) {
    file_path = path;
    std::wstring wpath = utf8_to_wide(path);
    HANDLE hf = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        err = "Failed to open .hpcmq model file: " + path;
        return false;
    }
    LARGE_INTEGER fsz = {};
    if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < (LONGLONG)sizeof(HpcmqHeader)) {
        CloseHandle(hf);
        err = "Invalid or truncated .hpcmq file: " + path;
        return false;
    }
    HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) {
        CloseHandle(hf);
        err = "CreateFileMapping failed for: " + path;
        return false;
    }
    const uint8_t* ptr = (const uint8_t*)MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!ptr) {
        CloseHandle(hm); CloseHandle(hf);
        err = "MapViewOfFile failed for: " + path;
        return false;
    }
    hFile_ = hf;
    hMap_ = hm;
    mapped_ = ptr;
    file_size_ = (size_t)fsz.QuadPart;

    std::memcpy(&hdr, mapped_, sizeof(HpcmqHeader));
    if (std::memcmp(hdr.magic, HPCMQ_MAGIC, 8) != 0 || hdr.version != 1) {
        err = "Invalid .hpcmq magic or unsupported version";
        return false;
    }
    size_t dir_end = sizeof(HpcmqHeader) + (size_t)hdr.num_tensors * sizeof(HpcmqTensorEntry);
    if (dir_end > file_size_) {
        err = "Corrupted .hpcmq directory";
        return false;
    }

    index_.clear();
    index_.reserve(hdr.num_tensors * 2);
    const auto* entries = reinterpret_cast<const HpcmqTensorEntry*>(mapped_ + sizeof(HpcmqHeader));
    for (uint32_t i = 0; i < hdr.num_tensors; ++i) {
        const auto& e = entries[i];
        if (e.offset + e.nbytes > file_size_) {
            err = "Tensor out of file bounds: " + std::string(e.name);
            return false;
        }
        TensorView tv;
        tv.ptr = mapped_ + e.offset;
        tv.dtype = e.dtype;
        std::memcpy(tv.shape, e.shape, sizeof(tv.shape));
        tv.nbytes = e.nbytes;
        index_[std::string(e.name)] = tv;
    }

    // Load g_a
    {
        auto* tw = find_tensor("ga.c0.w", err); if (!tw) return false;
        auto* tb = find_tensor("ga.c0.b", err); if (!tb) return false;
        ga_c0_w = reinterpret_cast<const float*>(tw->ptr);
        ga_c0_b = reinterpret_cast<const float*>(tb->ptr);
    }
    if (!load_pconv_rb("ga.rb0", 96,  ga_rb0, prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("ga.rb1", 96,  ga_rb1, prepare_cpu_pack, err)) return false;
    if (!load_qlinear("ga.d1",        ga_d1,  prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("ga.rb2", 192, ga_rb2, prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("ga.rb3", 192, ga_rb3, prepare_cpu_pack, err)) return false;
    if (!load_qlinear("ga.d2",        ga_d2,  prepare_cpu_pack, err)) return false;
    ga_rbm.resize(hdr.g_mid_blocks);
    for (uint32_t k = 0; k < hdr.g_mid_blocks; ++k) {
        if (!load_pconv_rb("ga.rbm" + std::to_string(k), 384, ga_rbm[k], prepare_cpu_pack, err)) return false;
    }
    if (!load_qlinear("ga.d3", ga_d3, prepare_cpu_pack, err)) return false;

    // Load g_s
    if (!load_qlinear("gs.u0", gs_u0, prepare_cpu_pack, err)) return false;
    gs_rbm.resize(hdr.g_mid_blocks);
    for (uint32_t k = 0; k < hdr.g_mid_blocks; ++k) {
        if (!load_pconv_rb("gs.rbm" + std::to_string(k), 384, gs_rbm[k], prepare_cpu_pack, err)) return false;
    }
    if (!load_qlinear("gs.u1",        gs_u1,  prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("gs.rb0", 192, gs_rb0, prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("gs.rb1", 192, gs_rb1, prepare_cpu_pack, err)) return false;
    if (!load_qlinear("gs.u2",        gs_u2,  prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("gs.rb2", 96,  gs_rb2, prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("gs.rb3", 96,  gs_rb3, prepare_cpu_pack, err)) return false;
    {
        auto* tw = find_tensor("gs.cl.w", err); if (!tw) return false;
        auto* tb = find_tensor("gs.cl.b", err); if (!tb) return false;
        gs_cl_w = reinterpret_cast<const float*>(tw->ptr);
        gs_cl_b = reinterpret_cast<const float*>(tb->ptr);
    }

    // Load h_a
    if (!load_pconv_rb("ha.rb0", 320, ha_rb0, prepare_cpu_pack, err)) return false;
    if (!load_qlinear("ha.d1",        ha_d1,  prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("ha.rb1", 256, ha_rb1, prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("ha.rb2", 256, ha_rb2, prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("ha.rb3", 256, ha_rb3, prepare_cpu_pack, err)) return false;
    if (!load_qlinear("ha.d2",        ha_d2,  prepare_cpu_pack, err)) return false;

    // Load h_s
    if (!load_qlinear("hs.u0",        hs_u0,  prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("hs.rb0", 256, hs_rb0, prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("hs.rb1", 256, hs_rb1, prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("hs.rb2", 256, hs_rb2, prepare_cpu_pack, err)) return false;
    if (!load_qlinear("hs.u1",        hs_u1,  prepare_cpu_pack, err)) return false;
    if (!load_pconv_rb("hs.rb3", 640, hs_rb3, prepare_cpu_pack, err)) return false;

    // Spatial priors
    sp12_b1.resize(hdr.sp_s12_b1);
    for (uint32_t k = 0; k < hdr.sp_s12_b1; ++k)
        if (!load_dwconv_rb("sp12.b1." + std::to_string(k), 960, sp12_b1[k], prepare_cpu_pack, err)) return false;
    sp12_b2.resize(hdr.sp_s12_b2);
    for (uint32_t k = 0; k < hdr.sp_s12_b2; ++k)
        if (!load_dwconv_rb("sp12.b2." + std::to_string(k), 960, sp12_b2[k], prepare_cpu_pack, err)) return false;
    if (!load_qlinear("sp12.out", sp12_out, prepare_cpu_pack, err)) return false;

    sp3_b1.resize(hdr.sp_s3_b1);
    for (uint32_t k = 0; k < hdr.sp_s3_b1; ++k)
        if (!load_dwconv_rb("sp3.b1." + std::to_string(k), 960, sp3_b1[k], prepare_cpu_pack, err)) return false;
    sp3_b2.resize(hdr.sp_s3_b2);
    for (uint32_t k = 0; k < hdr.sp_s3_b2; ++k)
        if (!load_dwconv_rb("sp3.b2." + std::to_string(k), 960, sp3_b2[k], prepare_cpu_pack, err)) return false;
    if (!load_qlinear("sp3.out", sp3_out, prepare_cpu_pack, err)) return false;

    // Adaptors
    if (!load_qlinear("adp.s1.0", adp_s1[0], prepare_cpu_pack, err)) return false;
    for (int i = 0; i < 3; ++i)
        if (!load_qlinear("adp.s2." + std::to_string(i), adp_s2[i], prepare_cpu_pack, err)) return false;
    for (int i = 0; i < 6; ++i)
        if (!load_qlinear("adp.s3." + std::to_string(i), adp_s3[i], prepare_cpu_pack, err)) return false;

    {
        auto* t = find_tensor("adaptive_params", err); if (!t) return false;
        adaptive_params = reinterpret_cast<const float*>(t->ptr);
    }

    // CrossAttentionCells
    auto load_attn = [&](const std::string& tag, int32_t ws, CrossAttnWeights& a) -> bool {
        a.C = 640; a.window_size = ws; a.num_heads = 32;
        return load_qlinear("attn." + tag + ".q", a.q, prepare_cpu_pack, err) &&
               load_qlinear("attn." + tag + ".k", a.k, prepare_cpu_pack, err) &&
               load_qlinear("attn." + tag + ".v", a.v, prepare_cpu_pack, err) &&
               load_qlinear("attn." + tag + ".o", a.o, prepare_cpu_pack, err);
    };
    if (!load_attn("s1", 4, attn_s1)) return false;
    if (!load_attn("s2", 8, attn_s2)) return false;
    if (!load_attn("s3", 8, attn_s3)) return false;

    if (!load_qlinear("ctx.0", ctx0, prepare_cpu_pack, err)) return false;
    if (!load_qlinear("ctx.1", ctx1, prepare_cpu_pack, err)) return false;

    // Entropy tables
    auto* tmh = find_tensor("ent.means_hyper",  err); if (!tmh) return false;
    auto* tsh = find_tensor("ent.scales_hyper", err); if (!tsh) return false;
    auto* tst = find_tensor("ent.scale_table",  err); if (!tst) return false;
    auto* tcz = find_tensor("ent.cdf_z",        err); if (!tcz) return false;
    auto* tlz = find_tensor("ent.len_z",        err); if (!tlz) return false;
    auto* toz = find_tensor("ent.off_z",        err); if (!toz) return false;
    auto* tcy = find_tensor("ent.cdf_y",        err); if (!tcy) return false;
    auto* tly = find_tensor("ent.len_y",        err); if (!tly) return false;
    auto* toy = find_tensor("ent.off_y",        err); if (!toy) return false;

    means_hyper  = reinterpret_cast<const float*>(tmh->ptr);
    scales_hyper = reinterpret_cast<const float*>(tsh->ptr);
    scale_table  = reinterpret_cast<const float*>(tst->ptr);

    cdf_z.init((int32_t)hdr.N, (int32_t)hdr.max_cdf_z_len,
               reinterpret_cast<const int32_t*>(tcz->ptr),
               reinterpret_cast<const int32_t*>(tlz->ptr),
               reinterpret_cast<const int32_t*>(toz->ptr));
    cdf_y.init((int32_t)hdr.num_scales, (int32_t)hdr.max_cdf_y_len,
               reinterpret_cast<const int32_t*>(tcy->ptr),
               reinterpret_cast<const int32_t*>(tly->ptr),
               reinterpret_cast<const int32_t*>(toy->ptr));
    scale_lookup.init(scale_table, (int32_t)hdr.num_scales);

    return true;
}

} // namespace hpcm
