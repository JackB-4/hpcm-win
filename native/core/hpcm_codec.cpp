#define NOMINMAX
#ifndef HPCM_CORE_EXPORTS
#define HPCM_CORE_EXPORTS
#endif
#include "../include/hpcm_capi.h"
#include "../include/hpcm_engine.h"
#include "../include/hpcm_wic_io.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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

static constexpr uint64_t GRID_TILE_TRIGGER_PX  = 20000000ull; // >20 MP
static constexpr uint32_t GRID_TILE_TRIGGER_DIM = 8192u;       // or >8192 px on either side
static constexpr uint32_t GRID_TILE_MAX_STEP    = 3584u;       // + 2*32 overlap <= 3648 (pads to <=3840, <1.4 GB VRAM!)
static constexpr uint32_t GRID_TILE_OVERLAP     = 32u;         // 64px feathered blend band across every shared edge

bool should_use_grid_tiling(uint32_t w, uint32_t h, uint32_t& out_max_step) {
    if (std::getenv("HPCM_NO_GRID_TILE")) return false;
    if (const char* f = std::getenv("HPCM_FORCE_GRID_TILE")) {
        int v = std::atoi(f);
        out_max_step = (v >= 256 && v <= 4096) ? (uint32_t)v : 512u;
        return (w > out_max_step || h > out_max_step);
    }
    out_max_step = GRID_TILE_MAX_STEP;
    return ((uint64_t)w * h > GRID_TILE_TRIGGER_PX) || (w > GRID_TILE_TRIGGER_DIM) || (h > GRID_TILE_TRIGGER_DIM);
}

void compute_grid_layout(uint32_t w, uint32_t h, uint32_t max_step,
                         uint32_t& cols, uint32_t& rows, uint32_t& ov) {
    cols = std::max(1u, (w + max_step - 1u) / max_step);
    rows = std::max(1u, (h + max_step - 1u) / max_step);
    ov = GRID_TILE_OVERLAP;
    if (cols > 1u) ov = std::min(ov, std::max(0u, (w / cols) / 4u));
    if (rows > 1u) ov = std::min(ov, std::max(0u, (h / rows) / 4u));
}

void attach_tile_progress(hpcm::HpcmBackend& backend, HpcmProgressFn fn, void* ud,
                          uint32_t tile_idx, uint32_t tile_count, bool is_encode) {
    if (!fn) {
        backend.set_progress_cb(nullptr);
        return;
    }
    backend.set_progress_cb([fn, ud, tile_idx, tile_count, is_encode](int32_t pct, int32_t cap, const char* stage) -> bool {
        if (pct < 0 && cap < 0) return fn(-1, -1, nullptr, ud) == 0;
        if (stage && stage[0] == '@') return true; // Suppress per-tile @DEV/@DIM overrides
        int32_t p = std::clamp(pct, 0, 1000);
        int32_t c = std::clamp(cap, p, 1000);
        int32_t g_pm  = 1 + (int32_t)(((uint64_t)tile_idx * 979ull + ((uint64_t)p * 979ull) / 1000ull) / tile_count);
        int32_t g_cap = 1 + (int32_t)(((uint64_t)tile_idx * 979ull + ((uint64_t)c * 979ull) / 1000ull) / tile_count);
        g_pm  = std::clamp(g_pm,  1, 980);
        g_cap = std::clamp(g_cap, g_pm, 980);
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "%s tile %u of %u...",
                      is_encode ? "Encoding" : "Decoding", tile_idx + 1u, tile_count);
        return fn(g_pm, g_cap, lbl, ud) == 0;
    });
}

void blend_rgba_row(uint8_t* dst, const uint8_t* src, size_t nbytes, uint32_t alpha_256) {
    uint32_t inv = 256u - alpha_256;
    for (size_t i = 0; i < nbytes; ++i) {
        dst[i] = (uint8_t)((dst[i] * inv + src[i] * alpha_256 + 128u) >> 8);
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
    std::vector<uint8_t> tiled_payload;
    uint32_t tiled_cols = 0, tiled_rows = 0;
    uint32_t tiled_z_sum = 0, tiled_y_sum = 0;
    uint32_t max_step = GRID_TILE_MAX_STEP;
    const bool use_tiled = should_use_grid_tiling(width, height, max_step);

    std::string err;
    bool used_gpu = ctx->backend->is_gpu();
    std::string used_dev = ctx->device_name;
    try {
        bool ok = true;
        if (use_tiled) {
            uint32_t cols = 1u, rows = 1u, ov = 0u;
            compute_grid_layout(width, height, max_step, cols, rows, ov);
            uint32_t num_tiles = cols * rows;
            tiled_cols = cols;
            tiled_rows = rows;

            std::vector<hpcm::HpcmTileEntry> entries(num_tiles);
            std::vector<std::vector<uint8_t>> tile_zs(num_tiles);
            std::vector<std::vector<uint8_t>> tile_ys(num_tiles);
            std::vector<uint8_t> tile_rgb;

            std::unique_ptr<hpcm::HpcmModel> fb_cpu_model;
            std::unique_ptr<hpcm::HpcmBackend> fb_cpu_backend;
            hpcm::HpcmBackend* active_be = ctx->backend.get();

            for (uint32_t r = 0; r < rows && ok; ++r) {
                uint32_t iy0 = (uint32_t)(((uint64_t)r * height) / rows);
                uint32_t iy1 = (uint32_t)(((uint64_t)(r + 1u) * height) / rows);
                uint32_t y0 = (r > 0u) ? (iy0 - ov) : 0u;
                uint32_t y1 = (r + 1u < rows) ? (iy1 + ov) : height;
                uint32_t th = y1 - y0;

                for (uint32_t c = 0; c < cols && ok; ++c) {
                    uint32_t ti = r * cols + c;
                    uint32_t ix0 = (uint32_t)(((uint64_t)c * width) / cols);
                    uint32_t ix1 = (uint32_t)(((uint64_t)(c + 1u) * width) / cols);
                    uint32_t x0 = (c > 0u) ? (ix0 - ov) : 0u;
                    uint32_t x1 = (c + 1u < cols) ? (ix1 + ov) : width;
                    uint32_t tw = x1 - x0;

                    tile_rgb.resize((size_t)tw * th * 3u);
                    for (uint32_t ty = 0; ty < th; ++ty) {
                        std::memcpy(tile_rgb.data() + (size_t)ty * tw * 3u,
                                    rgb + (size_t)(y0 + ty) * stride_bytes + (size_t)x0 * 3u,
                                    (size_t)tw * 3u);
                    }

                    hpcm::EncodedStreams ts;
                    attach_tile_progress(*active_be, ctx->prog_fn, ctx->prog_ud, ti, num_tiles, true);
                    ok = active_be->encode(tile_rgb.data(), tw, th, tw * 3u, ts, err);
                    if (!ok && active_be == ctx->backend.get() && can_fallback_to_cpu(ctx) && is_gpu_oom_error(err)) {
                        fb_cpu_model = std::make_unique<hpcm::HpcmModel>();
                        std::string load_err;
                        if (!fb_cpu_model->load(ctx->model_path, true, load_err)) {
                            err = err + " (CPU fallback load failed: " + load_err + ")";
                            break;
                        }
                        fb_cpu_backend = hpcm::create_cpu_backend(*fb_cpu_model, ctx->num_threads);
                        active_be = fb_cpu_backend.get();
                        used_gpu = false;
                        used_dev = active_be->device_name() + " (VRAM fallback)";
                        if (ctx->prog_fn) {
                            std::string dev_tag = "@DEV:" + used_dev;
                            if (ctx->prog_fn(0, 0, dev_tag.c_str(), ctx->prog_ud) != 0) {
                                err = "Cancelled by user"; ok = false; break;
                            }
                        }
                        attach_tile_progress(*active_be, ctx->prog_fn, ctx->prog_ud, ti, num_tiles, true);
                        err.clear();
                        ts = {};
                        ok = active_be->encode(tile_rgb.data(), tw, th, tw * 3u, ts, err);
                    }
                    if (!ok) break;

                    entries[ti] = {x0, y0, tw, th, ts.shape_w, ts.shape_h,
                                   (uint32_t)ts.z_stream.size(), (uint32_t)ts.y_stream.size()};
                    tiled_z_sum += entries[ti].z_len;
                    tiled_y_sum += entries[ti].y_len;
                    tile_zs[ti] = std::move(ts.z_stream);
                    tile_ys[ti] = std::move(ts.y_stream);
                }
            }
            attach_progress(*ctx->backend, ctx->prog_fn, ctx->prog_ud);

            if (ok) {
                hpcm::HpcmTileGridHeader gh = {};
                gh.grid_cols   = cols;
                gh.grid_rows   = rows;
                gh.tile_step_w = (width + cols - 1u) / cols;
                gh.tile_step_h = (height + rows - 1u) / rows;
                gh.overlap_px  = ov;
                gh.reserved    = 0u;

                size_t payload_bytes = sizeof(gh) + (size_t)num_tiles * sizeof(hpcm::HpcmTileEntry);
                for (uint32_t ti = 0; ti < num_tiles; ++ti) {
                    payload_bytes += tile_zs[ti].size() + tile_ys[ti].size();
                }
                if (payload_bytes > 0xFFFFFFFFull) {
                    ok = false;
                    err = "Encoded tiled bitstream exceeds 4 GiB container limit";
                } else {
                    tiled_payload.resize(payload_bytes);
                    size_t poff = 0;
                    std::memcpy(tiled_payload.data() + poff, &gh, sizeof(gh)); poff += sizeof(gh);
                    std::memcpy(tiled_payload.data() + poff, entries.data(), (size_t)num_tiles * sizeof(hpcm::HpcmTileEntry));
                    poff += (size_t)num_tiles * sizeof(hpcm::HpcmTileEntry);
                    for (uint32_t ti = 0; ti < num_tiles; ++ti) {
                        if (!tile_zs[ti].empty()) {
                            std::memcpy(tiled_payload.data() + poff, tile_zs[ti].data(), tile_zs[ti].size());
                            poff += tile_zs[ti].size();
                        }
                        if (!tile_ys[ti].empty()) {
                            std::memcpy(tiled_payload.data() + poff, tile_ys[ti].data(), tile_ys[ti].size());
                            poff += tile_ys[ti].size();
                        }
                    }
                    streams.pad_w = width;
                    streams.pad_h = height;
                }
            }
        } else {
            ok = ctx->backend->encode(rgb, width, height, stride_bytes, streams, err);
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
        }
        if (!ok) {
            set_err(err);
            return (err == "Cancelled by user") ? -99 : -2;
        }
    } catch (const std::bad_alloc&) {
        attach_progress(*ctx->backend, ctx->prog_fn, ctx->prog_ud);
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
    h.flags = (thumb.empty() ? 0u : hpcm::HPCMV2_FLAG_HAS_THUMB) |
              (ctx->model.hdr.model_type == hpcm::MODEL_HPCM_LARGE ? hpcm::HPCMV2_FLAG_IS_LARGE : 0u) |
              (use_tiled ? hpcm::HPCMV2_FLAG_TILED : 0u);
    h.model_hash = ctx->model.hdr.model_hash;
    h.thumb_len = (uint32_t)thumb.size();
    std::strncpy(h.model_name, ctx->model.hdr.model_name, sizeof(h.model_name) - 1);

    size_t total = 0;
    uint8_t* buf = nullptr;
    if (use_tiled) {
        h.shape_w = tiled_cols;
        h.shape_h = tiled_rows;
        h.z_len   = 0u;
        h.y_len   = (uint32_t)tiled_payload.size();
        h.crc32   = crc32_compute(tiled_payload.data(), tiled_payload.size()) ^ 0xFFFFFFFFu;
        total = h.header_size + thumb.size() + tiled_payload.size();
        buf = (uint8_t*)std::malloc(total);
        if (!buf) { set_err("Out of memory"); return -3; }
        size_t off = 0;
        std::memcpy(buf + off, &h, sizeof(h)); off += sizeof(h);
        if (!thumb.empty()) { std::memcpy(buf + off, thumb.data(), thumb.size()); off += thumb.size(); }
        std::memcpy(buf + off, tiled_payload.data(), tiled_payload.size());
    } else {
        h.shape_h = streams.shape_h;
        h.shape_w = streams.shape_w;
        h.z_len = (uint32_t)streams.z_stream.size();
        h.y_len = (uint32_t)streams.y_stream.size();
        uint32_t crc = crc32_compute(streams.z_stream.data(), streams.z_stream.size());
        crc = crc32_compute(streams.y_stream.data(), streams.y_stream.size(), crc);
        h.crc32 = crc ^ 0xFFFFFFFFu;
        total = h.header_size + thumb.size() + streams.z_stream.size() + streams.y_stream.size();
        buf = (uint8_t*)std::malloc(total);
        if (!buf) { set_err("Out of memory"); return -3; }
        size_t off = 0;
        std::memcpy(buf + off, &h, sizeof(h)); off += sizeof(h);
        if (!thumb.empty()) { std::memcpy(buf + off, thumb.data(), thumb.size()); off += thumb.size(); }
        if (!streams.z_stream.empty()) { std::memcpy(buf + off, streams.z_stream.data(), streams.z_stream.size()); off += streams.z_stream.size(); }
        if (!streams.y_stream.empty()) { std::memcpy(buf + off, streams.y_stream.data(), streams.y_stream.size()); off += streams.y_stream.size(); }
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    *out_buf = buf;
    *out_size = total;

    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
        out_stats->width = width;
        out_stats->height = height;
        out_stats->pad_w = streams.pad_w;
        out_stats->pad_h = streams.pad_h;
        out_stats->y_bytes = use_tiled ? tiled_y_sum : h.y_len;
        out_stats->z_bytes = use_tiled ? tiled_z_sum : h.z_len;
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
    uint8_t* direct_pix = nullptr;
    std::string err;
    bool used_gpu = ctx->backend->is_gpu();
    std::string used_dev = ctx->device_name;
    const bool is_tiled = (h.flags & hpcm::HPCMV2_FLAG_TILED) != 0u;
    try {
        bool ok = true;
        if (is_tiled) {
            if (h.y_len < sizeof(hpcm::HpcmTileGridHeader)) {
                set_err("Corrupted tiled .hpcm header");
                return -3;
            }
            hpcm::HpcmTileGridHeader gh = {};
            std::memcpy(&gh, y_ptr, sizeof(gh));
            if (gh.grid_cols == 0u || gh.grid_rows == 0u ||
                (uint64_t)gh.grid_cols * gh.grid_rows > 65536ull) {
                set_err("Invalid tiled .hpcm grid dimensions");
                return -3;
            }
            uint32_t num_tiles = gh.grid_cols * gh.grid_rows;
            size_t table_bytes = sizeof(gh) + (size_t)num_tiles * sizeof(hpcm::HpcmTileEntry);
            if (table_bytes > h.y_len) {
                set_err("Truncated tiled .hpcm table");
                return -3;
            }
            std::vector<hpcm::HpcmTileEntry> entries(num_tiles);
            std::memcpy(entries.data(), y_ptr + sizeof(gh), (size_t)num_tiles * sizeof(hpcm::HpcmTileEntry));

            std::vector<size_t> tile_z_off(num_tiles), tile_y_off(num_tiles);
            size_t cur = table_bytes;
            for (uint32_t ti = 0; ti < num_tiles; ++ti) {
                const auto& te = entries[ti];
                if (te.w == 0u || te.h == 0u ||
                    (uint64_t)te.x0 + te.w > h.orig_w ||
                    (uint64_t)te.y0 + te.h > h.orig_h ||
                    cur + (uint64_t)te.z_len + te.y_len > h.y_len) {
                    set_err("Corrupted tiled .hpcm tile entry");
                    return -3;
                }
                tile_z_off[ti] = cur; cur += te.z_len;
                tile_y_off[ti] = cur; cur += te.y_len;
            }

            uint32_t ov = gh.overlap_px;
            uint64_t out_bytes = (uint64_t)h.orig_w * (uint64_t)h.orig_h * 4ull;
            direct_pix = (uint8_t*)std::malloc((size_t)out_bytes);
            if (!direct_pix) {
                set_err("Out of system memory (image exceeds available RAM)");
                return -6;
            }
            std::vector<uint8_t> prev_seam_row;
            if (gh.grid_rows > 1u && ov > 0u) {
                prev_seam_row.resize((size_t)(2u * ov) * h.orig_w * 4u);
            }
            std::vector<uint8_t> tile_rgba;

            std::unique_ptr<hpcm::HpcmModel> fb_cpu_model;
            std::unique_ptr<hpcm::HpcmBackend> fb_cpu_backend;
            hpcm::HpcmBackend* active_be = ctx->backend.get();

            for (uint32_t r = 0; r < gh.grid_rows && ok; ++r) {
                uint32_t iy0 = (uint32_t)(((uint64_t)r * h.orig_h) / gh.grid_rows);
                uint32_t top_ov_h = (r > 0u && ov > 0u && iy0 >= ov && iy0 + ov <= h.orig_h) ? (2u * ov) : 0u;
                uint32_t top_ov_y0 = top_ov_h ? (iy0 - ov) : 0u;
                if (top_ov_h > 0u) {
                    std::memcpy(prev_seam_row.data(),
                                direct_pix + (size_t)top_ov_y0 * h.orig_w * 4u,
                                (size_t)top_ov_h * h.orig_w * 4u);
                }

                for (uint32_t c = 0; c < gh.grid_cols && ok; ++c) {
                    uint32_t ti = r * gh.grid_cols + c;
                    const auto& te = entries[ti];
                    tile_rgba.clear();
                    attach_tile_progress(*active_be, ctx->prog_fn, ctx->prog_ud, ti, num_tiles, false);
                    ok = active_be->decode(y_ptr + tile_z_off[ti], te.z_len,
                                           y_ptr + tile_y_off[ti], te.y_len,
                                           te.w, te.h, te.shape_w, te.shape_h,
                                           output_bgra != 0, tile_rgba, err);
                    if (!ok && active_be == ctx->backend.get() && can_fallback_to_cpu(ctx) && is_gpu_oom_error(err)) {
                        fb_cpu_model = std::make_unique<hpcm::HpcmModel>();
                        std::string load_err;
                        if (!fb_cpu_model->load(ctx->model_path, true, load_err)) {
                            err = err + " (CPU fallback load failed: " + load_err + ")";
                            break;
                        }
                        fb_cpu_backend = hpcm::create_cpu_backend(*fb_cpu_model, ctx->num_threads);
                        active_be = fb_cpu_backend.get();
                        used_gpu = false;
                        used_dev = active_be->device_name() + " (VRAM fallback)";
                        if (ctx->prog_fn) {
                            std::string dev_tag = "@DEV:" + used_dev;
                            if (ctx->prog_fn(0, 0, dev_tag.c_str(), ctx->prog_ud) != 0) {
                                err = "Cancelled by user"; ok = false; break;
                            }
                        }
                        attach_tile_progress(*active_be, ctx->prog_fn, ctx->prog_ud, ti, num_tiles, false);
                        err.clear();
                        tile_rgba.clear();
                        ok = active_be->decode(y_ptr + tile_z_off[ti], te.z_len,
                                               y_ptr + tile_y_off[ti], te.y_len,
                                               te.w, te.h, te.shape_w, te.shape_h,
                                               output_bgra != 0, tile_rgba, err);
                    }
                    if (!ok) break;

                    uint32_t left_blend_w = (c > 0u && ov > 0u) ? std::min(te.w, 2u * ov) : 0u;
                    for (uint32_t ty = 0; ty < te.h; ++ty) {
                        uint8_t* dst_row = direct_pix + ((size_t)(te.y0 + ty) * h.orig_w + te.x0) * 4u;
                        const uint8_t* src_row = tile_rgba.data() + (size_t)ty * te.w * 4u;
                        for (uint32_t lx = 0; lx < left_blend_w; ++lx) {
                            uint32_t a = (uint32_t)std::lround(((double)lx + 0.5) * 256.0 / (double)(2u * ov));
                            uint32_t ia = 256u - a;
                            size_t px = (size_t)lx * 4u;
                            dst_row[px + 0] = (uint8_t)((dst_row[px + 0] * ia + src_row[px + 0] * a + 128u) >> 8);
                            dst_row[px + 1] = (uint8_t)((dst_row[px + 1] * ia + src_row[px + 1] * a + 128u) >> 8);
                            dst_row[px + 2] = (uint8_t)((dst_row[px + 2] * ia + src_row[px + 2] * a + 128u) >> 8);
                            dst_row[px + 3] = 255u;
                        }
                        if (te.w > left_blend_w) {
                            std::memcpy(dst_row + (size_t)left_blend_w * 4u,
                                        src_row + (size_t)left_blend_w * 4u,
                                        (size_t)(te.w - left_blend_w) * 4u);
                        }
                    }
                }

                if (ok && top_ov_h > 0u) {
                    for (uint32_t ly = 0; ly < top_ov_h; ++ly) {
                        uint32_t a = (uint32_t)std::lround(((double)ly + 0.5) * 256.0 / (double)top_ov_h);
                        uint8_t* cur_row = direct_pix + (size_t)(top_ov_y0 + ly) * h.orig_w * 4u;
                        const uint8_t* prev_row = prev_seam_row.data() + (size_t)ly * h.orig_w * 4u;
                        blend_rgba_row(cur_row, prev_row, (size_t)h.orig_w * 4u, 256u - a);
                    }
                }
            }
            attach_progress(*ctx->backend, ctx->prog_fn, ctx->prog_ud);
            if (ok && ctx->backend->has_progress_cb()) {
                ctx->backend->notify_progress(980, 995, "Saving decoded image...");
            }
        } else {
            ok = ctx->backend->decode(z_ptr, h.z_len, y_ptr, h.y_len, h.orig_w, h.orig_h, h.shape_w, h.shape_h, output_bgra != 0, rgba, err);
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
        }
        if (!ok) {
            if (direct_pix) std::free(direct_pix);
            set_err(err);
            return (err == "Cancelled by user") ? -99 : -5;
        }
    } catch (const std::bad_alloc&) {
        if (direct_pix) std::free(direct_pix);
        attach_progress(*ctx->backend, ctx->prog_fn, ctx->prog_ud);
        set_err("Out of system memory (image exceeds available RAM)");
        return -6;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

    uint8_t* pix = direct_pix;
    if (!pix) {
        pix = (uint8_t*)std::malloc(rgba.size());
        if (!pix) { set_err("Out of memory"); return -6; }
        std::memcpy(pix, rgba.data(), rgba.size());
    }
    *out_pixels = pix;
    *out_width = h.orig_w;
    *out_height = h.orig_h;

    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
        out_stats->width = h.orig_w;
        out_stats->height = h.orig_h;
        out_stats->pad_w = is_tiled ? h.orig_w : (h.shape_w * 64);
        out_stats->pad_h = is_tiled ? h.orig_h : (h.shape_h * 64);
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
