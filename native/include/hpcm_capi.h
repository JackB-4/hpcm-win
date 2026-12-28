#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(HPCM_CORE_EXPORTS)
    #define HPCM_API __declspec(dllexport)
  #elif defined(HPCM_CORE_STATIC)
    #define HPCM_API
  #else
    #define HPCM_API __declspec(dllimport)
  #endif
#else
  #define HPCM_API __attribute__((visibility("default")))
#endif

typedef struct HpcmContext HpcmContext;

typedef enum HpcmDevice {
    HPCM_DEVICE_AUTO   = 0, // Prefer best GPU (CUDA PTX -> Vulkan XMX/WMMA -> D3D12 SM6.4), fallback to CPU
    HPCM_DEVICE_CPU    = 1,
    HPCM_DEVICE_GPU    = 2, // Any GPU (CUDA PTX -> Vulkan XMX/WMMA -> D3D12 SM6.4)
    HPCM_DEVICE_CUDA   = 3, // Force NVIDIA CUDA Driver PTX backend (zero-CUDA-toolkit)
    HPCM_DEVICE_D3D12  = 4, // Force Direct3D 12 HLSL SM 6.4 backend (universal NVIDIA/AMD/Intel)
    HPCM_DEVICE_VULKAN = 5, // Force Vulkan 1.3 Cooperative Matrix backend (Intel Arc XMX / AMD RDNA3+ WMMA / NVIDIA)
} HpcmDevice;

typedef struct HpcmStats {
    uint32_t width;
    uint32_t height;
    uint32_t pad_w;
    uint32_t pad_h;
    uint32_t y_bytes;
    uint32_t z_bytes;
    uint32_t thumb_bytes;
    uint32_t total_bytes;
    double   elapsed_ms;
    int32_t  used_gpu;
    uint64_t model_hash;
    char     model_name[48];
    char     device_name[128];
} HpcmStats;

typedef struct HpcmFileInfo {
    uint32_t version;       // 2 for HPCMBIT2, 1 for legacy HPCMBIT1
    uint32_t width;
    uint32_t height;
    uint32_t thumb_len;
    uint32_t z_len;
    uint32_t y_len;
    uint64_t model_hash;
    char     model_name[48];
} HpcmFileInfo;

// Optional progress callback:
//   permille in [0, 1000] (tenths of a percent, FLOP-weighted; 0 = setup/loading, 1..1000 = compute),
//   cap_permille in [permille, 1000] (soft ceiling for current stage).
//   Special values: permille == -1 && cap_permille == -1 means lightweight cancel-poll only (no UI update).
//   stage is a short ASCII status string (or "@DEV:<name>" / "@DIM:<W>x<H>" metadata tags).
// Return 0 to continue, non-zero to request immediate cancellation.
typedef int32_t (*HpcmProgressFn)(int32_t permille, int32_t cap_permille, const char* stage, void* user_data);

// Create a codec context loaded from a .hpcmq quantized model file.
// Returns NULL on failure (call hpcm_last_error()).
HPCM_API HpcmContext* hpcm_create(const char* model_hpcmq_path, HpcmDevice device, int32_t num_threads);
HPCM_API void         hpcm_destroy(HpcmContext* ctx);
HPCM_API void         hpcm_set_progress_callback(HpcmContext* ctx, HpcmProgressFn fn, void* user_data);

// Query active device info ("NVIDIA GeForce RTX 3070 (D3D12 SM6.4)" or "CPU AVX2 (16T)")
HPCM_API int32_t      hpcm_is_gpu(const HpcmContext* ctx);
HPCM_API const char*  hpcm_device_name(const HpcmContext* ctx);
HPCM_API uint64_t     hpcm_model_hash(const HpcmContext* ctx);
HPCM_API const char*  hpcm_model_name(const HpcmContext* ctx);

// Inspect a .hpcm file header without loading a neural model (instant, <0.1ms).
HPCM_API int32_t      hpcm_probe_memory(const uint8_t* data, size_t size, HpcmFileInfo* out_info);
HPCM_API int32_t      hpcm_probe_file(const char* hpcm_path, HpcmFileInfo* out_info);

// Extract embedded JPEG preview thumbnail from .hpcm v2 without decoding the neural model.
// Returns 0 on success (writes malloc'd buffer to *out_jpeg; free with hpcm_free), non-zero if none.
HPCM_API int32_t      hpcm_extract_thumbnail(const uint8_t* data, size_t size, uint8_t** out_jpeg, size_t* out_jpeg_size);

// Encode RGB8 (row-major H x W x 3) into a .hpcm v2 memory buffer.
// embed_thumb: 0 = no thumb (minimum file size), >0 = max thumbnail dimension (e.g. 160).
// Caller frees *out_buf with hpcm_free().
HPCM_API int32_t      hpcm_encode_rgb(
    HpcmContext* ctx,
    const uint8_t* rgb, uint32_t width, uint32_t height, uint32_t stride_bytes,
    int32_t embed_thumb_max_dim,
    uint8_t** out_buf, size_t* out_size,
    HpcmStats* out_stats);

// Decode a .hpcm v2 memory buffer into RGBA8 (or BGRA8 if bgra=1, ideal for Windows WIC!).
// Caller frees *out_pixels with hpcm_free().
HPCM_API int32_t      hpcm_decode_memory(
    HpcmContext* ctx,
    const uint8_t* data, size_t size,
    int32_t output_bgra,
    uint8_t** out_pixels, uint32_t* out_width, uint32_t* out_height,
    HpcmStats* out_stats);

// Convenience file-to-file APIs (supports PNG/JPG/BMP/TIFF/WebP/HEIC via built-in Windows WIC)
HPCM_API int32_t      hpcm_encode_file(
    HpcmContext* ctx,
    const char* input_image_path,
    const char* output_hpcm_path,
    int32_t embed_thumb_max_dim,
    HpcmStats* out_stats);

HPCM_API int32_t      hpcm_decode_file(
    HpcmContext* ctx,
    const char* input_hpcm_path,
    const char* output_png_path,
    HpcmStats* out_stats);

// Free buffers returned by hpcm_encode_rgb / hpcm_decode_memory / hpcm_extract_thumbnail
HPCM_API void         hpcm_free(void* ptr);

// Thread-local last error string
HPCM_API const char*  hpcm_last_error(void);

#ifdef __cplusplus
}
#endif
