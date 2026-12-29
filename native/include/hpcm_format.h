#pragma once
#include <cstdint>
#include <cstring>

namespace hpcm {

static constexpr char HPCMQ_MAGIC[8] = {'H','P','C','M','Q','0','0','1'};
static constexpr char HPCMBIT2_MAGIC[8] = {'H','P','C','M','B','I','T','2'};
static constexpr char HPCMBIT1_MAGIC[8] = {'H','P','C','M','B','I','T','1'};

enum HpcmModelType : uint32_t {
    MODEL_HPCM_BASE  = 0,
    MODEL_HPCM_LARGE = 1,
};

enum HpcmTensorDtype : uint32_t {
    DTYPE_F32 = 0,
    DTYPE_I8  = 1,
    DTYPE_I32 = 2,
};

#pragma pack(push, 1)
struct HpcmqHeader {
    char     magic[8];
    uint32_t version;         // 1
    uint32_t model_type;      // 0=Base, 1=Large
    uint32_t M;               // 320
    uint32_t N;               // 256
    uint32_t g_mid_blocks;    // 4 (Base) or 8 (Large)
    uint32_t sp_s12_b1;       // 2
    uint32_t sp_s12_b2;       // 1 (Base) or 2 (Large)
    uint32_t sp_s3_b1;        // 3 (Base) or 4 (Large)
    uint32_t sp_s3_b2;        // 2 (Base) or 3 (Large)
    uint32_t num_scales;      // 60
    uint32_t max_cdf_z_len;
    uint32_t max_cdf_y_len;
    uint64_t model_hash;      // FNV-1a 64-bit hash of weights
    uint32_t num_tensors;
    uint32_t reserved0;
    char     model_name[48];  // null-terminated UTF-8
    uint8_t  reserved[8];     // pad to 128 bytes
};
static_assert(sizeof(HpcmqHeader) == 128, "HpcmqHeader must be 128 bytes");

struct HpcmqTensorEntry {
    char     name[64];
    uint32_t dtype;           // HpcmTensorDtype
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t offset;          // 64-byte aligned byte offset from start of file
    uint64_t nbytes;
    uint8_t  reserved[24];    // pad to 128 bytes
};
static_assert(sizeof(HpcmqTensorEntry) == 128, "HpcmqTensorEntry must be 128 bytes");

// .hpcm v2 binary container header (88 bytes)
struct HpcmV2Header {
    char     magic[8];        // "HPCMBIT2"
    uint32_t header_size;     // 88
    uint32_t orig_w;
    uint32_t orig_h;
    uint32_t shape_h;         // z_hat height = pad_h / 64
    uint32_t shape_w;         // z_hat width  = pad_w / 64
    uint32_t flags;           // bit0: has_thumb, bit1: is_large
    uint64_t model_hash;
    uint32_t thumb_len;
    uint32_t z_len;
    uint32_t y_len;
    uint32_t crc32;           // optional CRC32 of z_stream + y_stream
    char     model_name[32];  // null-terminated hint
};
static_assert(sizeof(HpcmV2Header) == 88, "HpcmV2Header must be 88 bytes");
#pragma pack(pop)

static constexpr uint32_t HPCMV2_FLAG_HAS_THUMB = 1u << 0;
static constexpr uint32_t HPCMV2_FLAG_IS_LARGE  = 1u << 1;
static constexpr uint32_t HPCMV2_FLAG_TILED     = 1u << 2;

#pragma pack(push, 1)
// Tiled payload header stored right after HpcmV2Header + thumbnail when HPCMV2_FLAG_TILED is set.
// Allows encoding/decoding arbitrarily large images (e.g. 531 MP panoramas) at <1.5 GB peak GPU VRAM
// with smooth feathered overlap across tile boundaries (zero visible seams).
struct HpcmTileGridHeader {
    uint32_t grid_cols;
    uint32_t grid_rows;
    uint32_t tile_step_w;
    uint32_t tile_step_h;
    uint32_t overlap_px;
    uint32_t reserved;
};
static_assert(sizeof(HpcmTileGridHeader) == 24, "HpcmTileGridHeader must be 24 bytes");

struct HpcmTileEntry {
    uint32_t x0;
    uint32_t y0;
    uint32_t w;
    uint32_t h;
    uint32_t shape_w;
    uint32_t shape_h;
    uint32_t z_len;
    uint32_t y_len;
};
static_assert(sizeof(HpcmTileEntry) == 32, "HpcmTileEntry must be 32 bytes");
#pragma pack(pop)

} // namespace hpcm
