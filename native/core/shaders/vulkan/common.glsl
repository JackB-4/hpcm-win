// Shared Vulkan GLSL 450 helpers for LIC-HPCM v2.5+ (100% BIT-EXACT parity with CUDA/D3D12/CPU)
// Pure GLSL450 memory model + standard StorageBuffer SSBOs (zero BDA, full L1+L3 cache speed, 100% coherent!)
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require

// Full workgroup shared-memory + execution barrier (GLSL450 equivalent of HLSL GroupMemoryBarrierWithGroupSync)
#define GROUP_SYNC() do { memoryBarrierShared(); barrier(); } while (false)

const float QUANT_SC_TBL[16] = float[16](
    16.0f / (16.0f * 255.0f), 17.0f / (16.0f * 255.0f), 18.0f / (16.0f * 255.0f), 19.0f / (16.0f * 255.0f),
    20.0f / (16.0f * 255.0f), 21.0f / (16.0f * 255.0f), 22.0f / (16.0f * 255.0f), 23.0f / (16.0f * 255.0f),
    24.0f / (16.0f * 255.0f), 25.0f / (16.0f * 255.0f), 26.0f / (16.0f * 255.0f), 27.0f / (16.0f * 255.0f),
    28.0f / (16.0f * 255.0f), 29.0f / (16.0f * 255.0f), 30.0f / (16.0f * 255.0f), 31.0f / (16.0f * 255.0f)
);
const float QUANT_INV_TBL[16] = float[16](
    (16.0f * 255.0f) / 16.0f, (16.0f * 255.0f) / 17.0f, (16.0f * 255.0f) / 18.0f, (16.0f * 255.0f) / 19.0f,
    (16.0f * 255.0f) / 20.0f, (16.0f * 255.0f) / 21.0f, (16.0f * 255.0f) / 22.0f, (16.0f * 255.0f) / 23.0f,
    (16.0f * 255.0f) / 24.0f, (16.0f * 255.0f) / 25.0f, (16.0f * 255.0f) / 26.0f, (16.0f * 255.0f) / 27.0f,
    (16.0f * 255.0f) / 28.0f, (16.0f * 255.0f) / 29.0f, (16.0f * 255.0f) / 30.0f, (16.0f * 255.0f) / 31.0f
);
const float INIT_RCP_TBL[16] = float[16](
    32.0f / 33.0f, 32.0f / 35.0f, 32.0f / 37.0f, 32.0f / 39.0f,
    32.0f / 41.0f, 32.0f / 43.0f, 32.0f / 45.0f, 32.0f / 47.0f,
    32.0f / 49.0f, 32.0f / 51.0f, 32.0f / 53.0f, 32.0f / 55.0f,
    32.0f / 57.0f, 32.0f / 59.0f, 32.0f / 61.0f, 32.0f / 63.0f
);
const int S2_DY_H[8] = int[8](0, 1, 0, 1, 0, 1, 0, 1);
const int S2_DX_H[8] = int[8](0, 1, 1, 0, 0, 1, 1, 0);
const int PAT_4X4_H[16] = int[16](
    0, 4, 1, 5,
    6, 2, 7, 3,
    1, 5, 0, 4,
    7, 3, 6, 2
);
const int INV_CAT_H[64] = int[64](
    0, 4, 1, 5, 2, 6, 3, 7,
    4, 0, 5, 1, 6, 2, 7, 3,
    3, 7, 0, 4, 1, 5, 2, 6,
    7, 3, 4, 0, 5, 1, 6, 2,
    2, 6, 3, 7, 0, 4, 1, 5,
    6, 2, 7, 3, 4, 0, 5, 1,
    1, 5, 2, 6, 3, 7, 0, 4,
    5, 1, 6, 2, 7, 3, 4, 0
);

void det_quant_scales(float xmin, float xmax,
                      out precise float sc, out precise float inv_sc, out precise float center) {
    precise float rng = xmax - xmin;
    if (rng < 1e-8f) rng = 1e-8f;
    uint bits = floatBitsToUint(rng);
    uint ceil_bits = (bits + 0x0007FFFFu) & 0xFFF80000u;
    uint E = ceil_bits >> 23;
    uint idx = (ceil_bits >> 19) & 15u;
    sc     = QUANT_SC_TBL[idx]  * uintBitsToFloat(E << 23);
    inv_sc = QUANT_INV_TBL[idx] * uintBitsToFloat((254u - E) << 23);
    precise float c128 = 128.0f * sc;
    center = xmin + c128;
}

uint quant_f4_to_u32(vec4 v, float xmin, float inv_sc) {
    precise float d0 = v.x - xmin; precise float s0 = d0 * inv_sc;
    precise float d1 = v.y - xmin; precise float s1 = d1 * inv_sc;
    precise float d2 = v.z - xmin; precise float s2 = d2 * inv_sc;
    precise float d3 = v.w - xmin; precise float s3 = d3 * inv_sc;
    int q0 = clamp(int(roundEven(s0)), 0, 255) - 128;
    int q1 = clamp(int(roundEven(s1)), 0, 255) - 128;
    int q2 = clamp(int(roundEven(s2)), 0, 255) - 128;
    int q3 = clamp(int(roundEven(s3)), 0, 255) - 128;
    return (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8) | ((uint(q2) & 0xFFu) << 16) | ((uint(q3) & 0xFFu) << 24);
}

vec4 unpack_h4(uvec2 raw) {
    return vec4(unpackHalf2x16(raw.x), unpackHalf2x16(raw.y));
}

vec4 unpack_u2_f4(uvec2 r0, uvec2 r1) {
    return vec4(uintBitsToFloat(r0.x), uintBitsToFloat(r0.y), uintBitsToFloat(r1.x), uintBitsToFloat(r1.y));
}

uint pack_h2(float a, float b) {
    return packHalf2x16(vec2(a, b));
}

#define LOAD_F4_MODE(BUF, IDX, ISFP16) \
    (((ISFP16) != 0u) ? unpack_h4((BUF).d[(IDX)]) : unpack_u2_f4((BUF).d[(IDX) * 2u], (BUF).d[(IDX) * 2u + 1u]))

uint step_full_ch4(uint py, uint px, uint ch4, uint mode, uint step) {
    if (mode == 0u)      return (((py + px) & 1u) ^ step) * 40u + ch4;
    else if (mode == 1u) return ((((py & 1u) << 1) | (px & 1u)) ^ (3u - step)) * 20u + ch4;
    else                 return uint(INV_CAT_H[(step + 2u) * 8u + uint(PAT_4X4_H[(py & 3u) * 4u + (px & 3u)])]) * 10u + ch4;
}
