#define NOMINMAX
#ifndef HPCM_CORE_EXPORTS
#define HPCM_CORE_EXPORTS
#endif
#include "../include/hpcm_capi.h"
#include "../include/hpcm_engine.h"
#include "../include/hpcm_wic_io.h"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>

struct HpcmContext {
    hpcm::HpcmModel model;
    std::unique_ptr<hpcm::HpcmBackend> backend;
    std::string device_name;
    std::string model_name;
    std::string model_path;
    HpcmDevice  requested_device = HPCM_DEVICE_AUTO;
    int32_t     num_threads = 0;
    HpcmProgressFn prog_fn = nullptr;
    void*       prog_ud = nullptr;
    std::mutex mtx;
};

namespace {

thread_local std::string g_last_error;

void set_err(const std::string& s) { g_last_error = s; }

bool is_gpu_oom_error(const std::string& e) {
    if (e.empty() || e == "Cancelled by user") return false;
    if (e.find("GPU_OOM") != std::string::npos) return true;
    std::string low = e;
    for (char& ch : low) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
    return (low.find("out of memory") != std::string::npos) ||
           (low.find("vram") != std::string::npos);
}

bool can_fallback_to_cpu(const HpcmContext* ctx) {
    if (!ctx || !ctx->backend || !ctx->backend->is_gpu()) return false;
    return (ctx->requested_device == HPCM_DEVICE_AUTO || ctx->requested_device == HPCM_DEVICE_GPU);
}

void attach_progress(hpcm::HpcmBackend& backend, HpcmProgressFn fn, void* ud) {
    if (fn) {
        backend.set_progress_cb([fn, ud](int32_t pct, int32_t cap, const char* stage) -> bool {
            return fn(pct, cap, stage, ud) == 0;
        });
    } else {
        backend.set_progress_cb(nullptr);
    }
}

uint32_t crc32_compute(const uint8_t* data, size_t len, uint32_t init = 0xFFFFFFFFu) {
    uint32_t crc = init;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1));
        }
    }
    return crc;
}

bool read_all_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::wstring wp = hpcm::utf8_to_wide(path);
    HANDLE hf = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) { err = "Failed to open file: " + path; return false; }
    LARGE_INTEGER sz = {};
    GetFileSizeEx(hf, &sz);
    out.resize((size_t)sz.QuadPart);
    DWORD rd = 0;
    size_t off = 0;
    while (off < out.size()) {
        DWORD chunk = (DWORD)std::min<size_t>(out.size() - off, 64 * 1024 * 1024);
        if (!ReadFile(hf, out.data() + off, chunk, &rd, nullptr) || rd == 0) {
            CloseHandle(hf); err = "Read failed: " + path; return false;
        }
        off += rd;
    }
    CloseHandle(hf);
    return true;
}

bool write_all_bytes(const std::string& path, const uint8_t* data, size_t size, std::string& err) {
    std::wstring wp = hpcm::utf8_to_wide(path);
    HANDLE hf = CreateFileW(wp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) { err = "Failed to open file for writing: " + path; return false; }
    size_t off = 0;
    while (off < size) {
        DWORD chunk = (DWORD)std::min<size_t>(size - off, 64 * 1024 * 1024);
        DWORD wr = 0;
        if (!WriteFile(hf, data + off, chunk, &wr, nullptr) || wr != chunk) {
            CloseHandle(hf); err = "Write failed: " + path; return false;
        }
        off += wr;
    }
    CloseHandle(hf);
    return true;
}

} // namespace

extern "C" {

HPCM_API const char* hpcm_last_error(void) {
    return g_last_error.c_str();
}

HPCM_API void hpcm_free(void* ptr) {
    std::free(ptr);
}

HPCM_API HpcmContext* hpcm_create(const char* model_hpcmq_path, HpcmDevice device, int32_t num_threads) {
    if (!model_hpcmq_path || !*model_hpcmq_path) { set_err("Null model path"); return nullptr; }
    auto ctx = std::make_unique<HpcmContext>();
    std::string err;

    bool try_cuda   = (device == HPCM_DEVICE_AUTO || device == HPCM_DEVICE_GPU || device == HPCM_DEVICE_CUDA);
    bool try_vulkan = (device == HPCM_DEVICE_AUTO || device == HPCM_DEVICE_GPU || device == HPCM_DEVICE_VULKAN);
    bool try_d3d12  = (device == HPCM_DEVICE_AUTO || device == HPCM_DEVICE_GPU || device == HPCM_DEVICE_D3D12);
    if (device != HPCM_DEVICE_CUDA   && std::getenv("HPCM_DISABLE_CUDA"))   try_cuda = false;
    if (device != HPCM_DEVICE_VULKAN && std::getenv("HPCM_DISABLE_VULKAN")) try_vulkan = false;
    bool need_cpu_pack = (device == HPCM_DEVICE_CPU);

    // Load model (skip CPU packing if GPU succeeds to save ~85 MB RAM & ~15 ms startup!)
    if (!ctx->model.load(model_hpcmq_path, need_cpu_pack, err)) {
        set_err(err);
        return nullptr;
    }

    std::string gpu_err;
    if (try_cuda) {
        std::string cu_err;
        ctx->backend = hpcm::create_gpu_cuda_backend(ctx->model, cu_err);
        if (!ctx->backend) {
            gpu_err = "CUDA: " + cu_err;
            if (device == HPCM_DEVICE_CUDA) {
                set_err("CUDA backend failed: " + cu_err);
                return nullptr;
            }
        }
    }

    if (!ctx->backend && try_vulkan) {
        std::string vk_err;
        ctx->backend = hpcm::create_gpu_vulkan_backend(ctx->model, vk_err);
        if (!ctx->backend) {
            if (!gpu_err.empty()) gpu_err += "; ";
            gpu_err += "Vulkan: " + vk_err;
            if (device == HPCM_DEVICE_VULKAN) {
                set_err("Vulkan backend failed: " + vk_err);
                return nullptr;
            }
        }
    }

    if (!ctx->backend && try_d3d12) {
        std::string d3d_err;
        ctx->backend = hpcm::create_gpu_d3d12_backend(ctx->model, d3d_err);
        if (!ctx->backend) {
            if (!gpu_err.empty()) gpu_err += "; ";
            gpu_err += "D3D12: " + d3d_err;
            if (device == HPCM_DEVICE_GPU || device == HPCM_DEVICE_D3D12) {
                set_err("GPU backend failed: " + gpu_err);
                return nullptr;
            }
        }
    }

    if (!ctx->backend) {
        // Reload with CPU weight packing if we skipped it
        if (!need_cpu_pack) {
            if (!ctx->model.load(model_hpcmq_path, true, err)) {
                set_err(err);
                return nullptr;
            }
        }
        ctx->backend = hpcm::create_cpu_backend(ctx->model, num_threads);
    }

    ctx->model_path = model_hpcmq_path;
    ctx->requested_device = device;
    ctx->num_threads = num_threads;
    ctx->device_name = ctx->backend->device_name();
    ctx->model_name = std::string(ctx->model.hdr.model_name);
    return ctx.release();
}

HPCM_API void hpcm_destroy(HpcmContext* ctx) {
    delete ctx;
}

HPCM_API void hpcm_set_progress_callback(HpcmContext* ctx, HpcmProgressFn fn, void* user_data) {
    if (!ctx || !ctx->backend) return;
    ctx->prog_fn = fn;
    ctx->prog_ud = user_data;
    attach_progress(*ctx->backend, fn, user_data);
}

HPCM_API int32_t hpcm_is_gpu(const HpcmContext* ctx) {
    return (ctx && ctx->backend && ctx->backend->is_gpu()) ? 1 : 0;
}

HPCM_API const char* hpcm_device_name(const HpcmContext* ctx) {
    return ctx ? ctx->device_name.c_str() : "";
}

HPCM_API uint64_t hpcm_model_hash(const HpcmContext* ctx) {
    return ctx ? ctx->model.hdr.model_hash : 0;
}

HPCM_API const char* hpcm_model_name(const HpcmContext* ctx) {
    return ctx ? ctx->model_name.c_str() : "";
}

HPCM_API int32_t hpcm_probe_memory(const uint8_t* data, size_t size, HpcmFileInfo* out_info) {
    if (!data || !out_info || size < 12) { set_err("Invalid .hpcm buffer"); return -1; }
    std::memset(out_info, 0, sizeof(*out_info));
    if (size >= sizeof(hpcm::HpcmV2Header) && std::memcmp(data, hpcm::HPCMBIT2_MAGIC, 8) == 0) {
        hpcm::HpcmV2Header h;
        std::memcpy(&h, data, sizeof(h));
        if (h.header_size < sizeof(h) || (uint64_t)h.header_size + h.thumb_len + h.z_len + h.y_len > size) {
            set_err("Truncated .hpcm v2 file");
            return -2;
        }
        out_info->version = 2;
        out_info->width = h.orig_w;
        out_info->height = h.orig_h;
        out_info->thumb_len = h.thumb_len;
        out_info->z_len = h.z_len;
        out_info->y_len = h.y_len;
        out_info->model_hash = h.model_hash;
        std::memcpy(out_info->model_name, h.model_name, sizeof(h.model_name));
        return 0;
    }
    if (std::memcmp(data, hpcm::HPCMBIT1_MAGIC, 8) == 0) {
        out_info->version = 1;
        set_err("Legacy HPCMBIT1 v1 file detected (use legacy PyTorch tool or re-encode to v2)");
        return 1;
    }
    set_err("Not a valid .hpcm file (bad magic)");
    return -3;
}

HPCM_API int32_t hpcm_probe_file(const char* hpcm_path, HpcmFileInfo* out_info) {
    if (!hpcm_path || !out_info) { set_err("Null args"); return -1; }
    std::wstring wp = hpcm::utf8_to_wide(hpcm_path);
    HANDLE hf = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) { set_err("Cannot open file"); return -1; }
    LARGE_INTEGER fsz = {};
    GetFileSizeEx(hf, &fsz);
    uint8_t buf[128] = {};
    DWORD rd = 0;
    ReadFile(hf, buf, sizeof(buf), &rd, nullptr);
    CloseHandle(hf);
    if (rd >= sizeof(hpcm::HpcmV2Header) && std::memcmp(buf, hpcm::HPCMBIT2_MAGIC, 8) == 0) {
        hpcm::HpcmV2Header h;
        std::memcpy(&h, buf, sizeof(h));
        if ((uint64_t)h.header_size + h.thumb_len + h.z_len + h.y_len > (uint64_t)fsz.QuadPart) {
            set_err("Truncated .hpcm v2 file");
            return -2;
        }
        std::memset(out_info, 0, sizeof(*out_info));
        out_info->version = 2;
        out_info->width = h.orig_w;
        out_info->height = h.orig_h;
        out_info->thumb_len = h.thumb_len;
        out_info->z_len = h.z_len;
        out_info->y_len = h.y_len;
        out_info->model_hash = h.model_hash;
        std::memcpy(out_info->model_name, h.model_name, sizeof(h.model_name));
        return 0;
    }
    set_err("Not a valid .hpcm v2 file");
    return -3;
}

HPCM_API int32_t hpcm_extract_thumbnail(const uint8_t* data, size_t size, uint8_t** out_jpeg, size_t* out_jpeg_size) {
    if (!data || !out_jpeg || !out_jpeg_size || size < sizeof(hpcm::HpcmV2Header)) return -1;
    if (std::memcmp(data, hpcm::HPCMBIT2_MAGIC, 8) != 0) return -1;
    hpcm::HpcmV2Header h;
    std::memcpy(&h, data, sizeof(h));
    if (h.thumb_len == 0 || (uint64_t)h.header_size + h.thumb_len > size) return 1;
    uint8_t* p = (uint8_t*)std::malloc(h.thumb_len);
    if (!p) return -2;
    std::memcpy(p, data + h.header_size, h.thumb_len);
    *out_jpeg = p;
    *out_jpeg_size = h.thumb_len;
    return 0;
}

HPCM_API int32_t hpcm_encode_rgb(
    HpcmContext* ctx,
    const uint8_t* rgb, uint32_t width, uint32_t height, uint32_t stride_bytes,
    int32_t embed_thumb_max_dim,
    uint8_t** out_buf, size_t* out_size,
    HpcmStats* out_stats)
{
    if (!ctx || !rgb || !out_buf || !out_size || width == 0 || height == 0) {
        set_err("Invalid encode arguments");
        return -1;
    }
    if (stride_bytes == 0) stride_bytes = width * 3;
    std::lock_guard<std::mutex> lk(ctx->mtx);

    auto t0 = std::chrono::high_resolution_clock::now();
    if (ctx->backend->has_progress_cb()) {
        std::string dev_tag = "@DEV:" + ctx->device_name;
        char dim_tag[64];
        std::snprintf(dim_tag, sizeof(dim_tag), "@DIM:%ux%u", width, height);
        if (!ctx->backend->notify_progress(0, 0, dev_tag.c_str()) ||
            !ctx->backend->notify_progress(0, 0, dim_tag)) {
            set_err("Cancelled by user");
            return -99;
        }
    }
    hpcm::EncodedStreams streams;
    std::string err;
    bool used_gpu = ctx->backend->is_gpu();
    std::string used_dev = ctx->device_name;
    try {
        bool ok = ctx->backend->encode(rgb, width, height, stride_bytes, streams, err);
        if (!ok && can_fallback_to_cpu(ctx) && is_gpu_oom_error(err)) {
            if (ctx->backend->has_progress_cb()) {
                if (!ctx->backend->notify_progress(0, 0, "@RESET:Exceeds GPU VRAM - continuing on CPU...")) {
                    set_err("Cancelled by user");
                    return -99;
                }
            }
            hpcm::HpcmModel cpu_model;
            std::string load_err;
            if (!cpu_model.load(ctx->model_path, true, load_err)) {
                set_err(err + " (CPU fallback load failed: " + load_err + ")");
                return -2;
            }
            auto cpu = hpcm::create_cpu_backend(cpu_model, ctx->num_threads);
            attach_progress(*cpu, ctx->prog_fn, ctx->prog_ud);
            std::string fb_dev = cpu->device_name() + " (VRAM fallback)";
            if (cpu->has_progress_cb()) {
                std::string dev_tag = "@DEV:" + fb_dev;
                if (!cpu->notify_progress(0, 0, dev_tag.c_str())) {
                    set_err("Cancelled by user");
                    return -99;
                }
            }
            err.clear();
            streams = {};
            ok = cpu->encode(rgb, width, height, stride_bytes, streams, err);
            if (ok) {
                used_gpu = false;
                used_dev = std::move(fb_dev);
            }
        }
        if (!ok) {
            set_err(err);
            return (err == "Cancelled by user") ? -99 : -2;
        }
    } catch (const std::bad_alloc&) {
        set_err("Out of system memory (image exceeds available RAM)");
        return -3;
    }

    std::vector<uint8_t> thumb;
    if (embed_thumb_max_dim > 0) {
        if (!ctx->backend->notify_progress(980, 995, "Building preview thumbnail...")) {
            set_err("Cancelled by user");
            return -99;
        }
        hpcm::wic_encode_jpeg_thumb(rgb, width, height, stride_bytes, (uint32_t)embed_thumb_max_dim, thumb);
    }

    hpcm::HpcmV2Header h = {};
    std::memcpy(h.magic, hpcm::HPCMBIT2_MAGIC, 8);
    h.header_size = sizeof(hpcm::HpcmV2Header);
    h.orig_w = width;
    h.orig_h = height;
    h.shape_h = streams.shape_h;
    h.shape_w = streams.shape_w;
    h.flags = (thumb.empty() ? 0u : hpcm::HPCMV2_FLAG_HAS_THUMB) |
              (ctx->model.hdr.model_type == hpcm::MODEL_HPCM_LARGE ? hpcm::HPCMV2_FLAG_IS_LARGE : 0u);
    h.model_hash = ctx->model.hdr.model_hash;
    h.thumb_len = (uint32_t)thumb.size();
    h.z_len = (uint32_t)streams.z_stream.size();
    h.y_len = (uint32_t)streams.y_stream.size();
    uint32_t crc = crc32_compute(streams.z_stream.data(), streams.z_stream.size());
    crc = crc32_compute(streams.y_stream.data(), streams.y_stream.size(), crc);
    h.crc32 = crc ^ 0xFFFFFFFFu;
    std::strncpy(h.model_name, ctx->model.hdr.model_name, sizeof(h.model_name) - 1);

    size_t total = h.header_size + thumb.size() + streams.z_stream.size() + streams.y_stream.size();
    uint8_t* buf = (uint8_t*)std::malloc(total);
    if (!buf) { set_err("Out of memory"); return -3; }
    size_t off = 0;
    std::memcpy(buf + off, &h, sizeof(h)); off += sizeof(h);
    if (!thumb.empty()) { std::memcpy(buf + off, thumb.data(), thumb.size()); off += thumb.size(); }
    if (!streams.z_stream.empty()) { std::memcpy(buf + off, streams.z_stream.data(), streams.z_stream.size()); off += streams.z_stream.size(); }
    if (!streams.y_stream.empty()) { std::memcpy(buf + off, streams.y_stream.data(), streams.y_stream.size()); off += streams.y_stream.size(); }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    *out_buf = buf;
    *out_size = total;

    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
        out_stats->width = width;
        out_stats->height = height;
        out_stats->pad_w = streams.pad_w;
        out_stats->pad_h = streams.pad_h;
        out_stats->y_bytes = h.y_len;
        out_stats->z_bytes = h.z_len;
        out_stats->thumb_bytes = h.thumb_len;
        out_stats->total_bytes = (uint32_t)total;
        out_stats->elapsed_ms = ms;
        out_stats->used_gpu = used_gpu ? 1 : 0;
        out_stats->model_hash = h.model_hash;
        std::strncpy(out_stats->model_name, ctx->model.hdr.model_name, sizeof(out_stats->model_name) - 1);
        std::strncpy(out_stats->device_name, used_dev.c_str(), sizeof(out_stats->device_name) - 1);
    }
    return 0;
}

HPCM_API int32_t hpcm_decode_memory(
    HpcmContext* ctx,
    const uint8_t* data, size_t size,
    int32_t output_bgra,
    uint8_t** out_pixels, uint32_t* out_width, uint32_t* out_height,
    HpcmStats* out_stats)
{
    if (!ctx || !data || !out_pixels || !out_width || !out_height || size < sizeof(hpcm::HpcmV2Header)) {
        set_err("Invalid decode arguments");
        return -1;
    }
    if (std::memcmp(data, hpcm::HPCMBIT2_MAGIC, 8) != 0) {
        set_err("Not a valid .hpcm v2 (HPCMBIT2) bitstream");
        return -2;
    }
    hpcm::HpcmV2Header h;
    std::memcpy(&h, data, sizeof(h));
    if (h.header_size < sizeof(h) || (uint64_t)h.header_size + h.thumb_len + h.z_len + h.y_len > size) {
        set_err("Truncated .hpcm v2 bitstream");
        return -3;
    }
    if (h.model_hash != 0 && h.model_hash != ctx->model.hdr.model_hash) {
        set_err("Model mismatch: file requires model '" + std::string(h.model_name) + "' (different weights hash)");
        return -4;
    }

    const uint8_t* z_ptr = data + h.header_size + h.thumb_len;
    const uint8_t* y_ptr = z_ptr + h.z_len;

    std::lock_guard<std::mutex> lk(ctx->mtx);
    auto t0 = std::chrono::high_resolution_clock::now();
    if (ctx->backend->has_progress_cb()) {
        std::string dev_tag = "@DEV:" + ctx->device_name;
        char dim_tag[64];
        std::snprintf(dim_tag, sizeof(dim_tag), "@DIM:%ux%u", h.orig_w, h.orig_h);
        if (!ctx->backend->notify_progress(0, 0, dev_tag.c_str()) ||
            !ctx->backend->notify_progress(0, 0, dim_tag)) {
            set_err("Cancelled by user");
            return -99;
        }
    }
    std::vector<uint8_t> rgba;
    std::string err;
    bool used_gpu = ctx->backend->is_gpu();
    std::string used_dev = ctx->device_name;
    try {
        bool ok = ctx->backend->decode(z_ptr, h.z_len, y_ptr, h.y_len, h.orig_w, h.orig_h, h.shape_w, h.shape_h, output_bgra != 0, rgba, err);
        if (!ok && can_fallback_to_cpu(ctx) && is_gpu_oom_error(err)) {
            if (ctx->backend->has_progress_cb()) {
                if (!ctx->backend->notify_progress(0, 0, "@RESET:Exceeds GPU VRAM - continuing on CPU...")) {
                    set_err("Cancelled by user");
                    return -99;
                }
            }
            hpcm::HpcmModel cpu_model;
            std::string load_err;
            if (!cpu_model.load(ctx->model_path, true, load_err)) {
                set_err(err + " (CPU fallback load failed: " + load_err + ")");
                return -5;
            }
            auto cpu = hpcm::create_cpu_backend(cpu_model, ctx->num_threads);
            attach_progress(*cpu, ctx->prog_fn, ctx->prog_ud);
            std::string fb_dev = cpu->device_name() + " (VRAM fallback)";
            if (cpu->has_progress_cb()) {
                std::string dev_tag = "@DEV:" + fb_dev;
                if (!cpu->notify_progress(0, 0, dev_tag.c_str())) {
                    set_err("Cancelled by user");
                    return -99;
                }
            }
            err.clear();
            rgba.clear();
            ok = cpu->decode(z_ptr, h.z_len, y_ptr, h.y_len, h.orig_w, h.orig_h, h.shape_w, h.shape_h, output_bgra != 0, rgba, err);
            if (ok) {
                used_gpu = false;
                used_dev = std::move(fb_dev);
            }
        }
        if (!ok) {
            set_err(err);
            return (err == "Cancelled by user") ? -99 : -5;
        }
    } catch (const std::bad_alloc&) {
        set_err("Out of system memory (image exceeds available RAM)");
        return -6;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

    uint8_t* pix = (uint8_t*)std::malloc(rgba.size());
    if (!pix) { set_err("Out of memory"); return -6; }
    std::memcpy(pix, rgba.data(), rgba.size());
    *out_pixels = pix;
    *out_width = h.orig_w;
    *out_height = h.orig_h;

    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
        out_stats->width = h.orig_w;
        out_stats->height = h.orig_h;
        out_stats->pad_w = h.shape_w * 64;
        out_stats->pad_h = h.shape_h * 64;
        out_stats->y_bytes = h.y_len;
        out_stats->z_bytes = h.z_len;
        out_stats->thumb_bytes = h.thumb_len;
        out_stats->total_bytes = (uint32_t)size;
        out_stats->elapsed_ms = ms;
        out_stats->used_gpu = used_gpu ? 1 : 0;
        out_stats->model_hash = h.model_hash;
        std::strncpy(out_stats->model_name, h.model_name, sizeof(out_stats->model_name) - 1);
        std::strncpy(out_stats->device_name, used_dev.c_str(), sizeof(out_stats->device_name) - 1);
    }
    return 0;
}

HPCM_API int32_t hpcm_encode_file(
    HpcmContext* ctx,
    const char* input_image_path,
    const char* output_hpcm_path,
    int32_t embed_thumb_max_dim,
    HpcmStats* out_stats)
{
    std::vector<uint8_t> rgb;
    uint32_t w = 0, h = 0;
    std::string err;
    if (!hpcm::wic_load_rgb8(input_image_path, rgb, w, h, err)) {
        set_err(err);
        return -1;
    }
    uint8_t* buf = nullptr;
    size_t sz = 0;
    int32_t rc = hpcm_encode_rgb(ctx, rgb.data(), w, h, w * 3, embed_thumb_max_dim, &buf, &sz, out_stats);
    if (rc != 0) return rc;
    bool ok = write_all_bytes(output_hpcm_path, buf, sz, err);
    hpcm_free(buf);
    if (!ok) { set_err(err); return -2; }
    return 0;
}

HPCM_API int32_t hpcm_decode_file(
    HpcmContext* ctx,
    const char* input_hpcm_path,
    const char* output_png_path,
    HpcmStats* out_stats)
{
    std::vector<uint8_t> blob;
    std::string err;
    if (!read_all_bytes(input_hpcm_path, blob, err)) {
        set_err(err);
        return -1;
    }
    uint8_t* pix = nullptr;
    uint32_t w = 0, h = 0;
    int32_t rc = hpcm_decode_memory(ctx, blob.data(), blob.size(), 1, &pix, &w, &h, out_stats);
    if (rc != 0) return rc;
    if (ctx && ctx->backend && !ctx->backend->notify_progress(980, 998, "Saving image...")) {
        hpcm_free(pix);
        set_err("Cancelled by user");
        return -99;
    }
    bool ok = hpcm::wic_save_png_rgba(output_png_path, pix, w, h, true, err);
    hpcm_free(pix);
    if (!ok) { set_err(err); return -2; }
    return 0;
}

} // extern "C"
