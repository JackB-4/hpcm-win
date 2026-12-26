// Hyper-optimized Universal Direct3D 12 HLSL SM 6.4 compute kernels for LIC-HPCM v2.1+.
// Works on NVIDIA, AMD (RDNA/Vega dGPU & iGPU), and Intel (Arc / Iris Xe / UHD) with ZERO external DLLs!
// Uses SM 6.0 WaveActiveMin/Max (wave-size agnostic: SIMD8/16/32/64!), ByteAddressBuffer 128-bit Load4/Store4,
// FP16 (f16tof32/f32tof16) in g_a & g_s for 2x lower memory bandwidth (massive win on iGPUs too!),
// and 100% BIT-EXACT deterministic FP32/INT8 arithmetic in the entropy subnetwork (CPU <-> D3D12 <-> CUDA)!

// ============================================================================
// Shared deterministic constants & helpers
// ============================================================================
static const float QUANT_SC_TBL[16] = {
    16.0f / (16.0f * 255.0f), 17.0f / (16.0f * 255.0f), 18.0f / (16.0f * 255.0f), 19.0f / (16.0f * 255.0f),
    20.0f / (16.0f * 255.0f), 21.0f / (16.0f * 255.0f), 22.0f / (16.0f * 255.0f), 23.0f / (16.0f * 255.0f),
    24.0f / (16.0f * 255.0f), 25.0f / (16.0f * 255.0f), 26.0f / (16.0f * 255.0f), 27.0f / (16.0f * 255.0f),
    28.0f / (16.0f * 255.0f), 29.0f / (16.0f * 255.0f), 30.0f / (16.0f * 255.0f), 31.0f / (16.0f * 255.0f)
};
static const float QUANT_INV_TBL[16] = {
    (16.0f * 255.0f) / 16.0f, (16.0f * 255.0f) / 17.0f, (16.0f * 255.0f) / 18.0f, (16.0f * 255.0f) / 19.0f,
    (16.0f * 255.0f) / 20.0f, (16.0f * 255.0f) / 21.0f, (16.0f * 255.0f) / 22.0f, (16.0f * 255.0f) / 23.0f,
    (16.0f * 255.0f) / 24.0f, (16.0f * 255.0f) / 25.0f, (16.0f * 255.0f) / 26.0f, (16.0f * 255.0f) / 27.0f,
    (16.0f * 255.0f) / 28.0f, (16.0f * 255.0f) / 29.0f, (16.0f * 255.0f) / 30.0f, (16.0f * 255.0f) / 31.0f
};
static const float INIT_RCP_TBL[16] = {
    32.0f / 33.0f, 32.0f / 35.0f, 32.0f / 37.0f, 32.0f / 39.0f,
    32.0f / 41.0f, 32.0f / 43.0f, 32.0f / 45.0f, 32.0f / 47.0f,
    32.0f / 49.0f, 32.0f / 51.0f, 32.0f / 53.0f, 32.0f / 55.0f,
    32.0f / 57.0f, 32.0f / 59.0f, 32.0f / 61.0f, 32.0f / 63.0f
};
static const int S2_DY_H[8] = {0, 1, 0, 1, 0, 1, 0, 1};
static const int S2_DX_H[8] = {0, 1, 1, 0, 0, 1, 1, 0};
static const int PAT_4X4_H[4][4] = {
    {0, 4, 1, 5}, {6, 2, 7, 3}, {1, 5, 0, 4}, {7, 3, 6, 2}
};
static const int INV_CAT_H[8][8] = {
    {0, 4, 1, 5, 2, 6, 3, 7}, {4, 0, 5, 1, 6, 2, 7, 3},
    {3, 7, 0, 4, 1, 5, 2, 6}, {7, 3, 4, 0, 5, 1, 6, 2},
    {2, 6, 3, 7, 0, 4, 1, 5}, {6, 2, 7, 3, 4, 0, 5, 1},
    {1, 5, 2, 6, 3, 7, 0, 4}, {5, 1, 6, 2, 7, 3, 4, 0}
};

void det_quant_scales(precise float xmin, precise float xmax, out precise float sc, out precise float inv_sc, out precise float center) {
    precise float rng = xmax - xmin;
    if (rng < 1e-8f) rng = 1e-8f;
    uint bits = asuint(rng);
    uint ceil_bits = (bits + 0x0007FFFFu) & 0xFFF80000u;
    uint E = ceil_bits >> 23;
    uint idx = (ceil_bits >> 19) & 15u;
    sc     = QUANT_SC_TBL[idx]  * asfloat(E << 23);
    inv_sc = QUANT_INV_TBL[idx] * asfloat((254u - E) << 23);
    center = xmin + 128.0f * sc;
}

uint quant_f4_to_u32(float4 v, precise float xmin, precise float inv_sc) {
    precise float d0 = v.x - xmin, s0 = d0 * inv_sc;
    precise float d1 = v.y - xmin, s1 = d1 * inv_sc;
    precise float d2 = v.z - xmin, s2 = d2 * inv_sc;
    precise float d3 = v.w - xmin, s3 = d3 * inv_sc;
    int q0 = clamp((int)round(s0), 0, 255) - 128;
    int q1 = clamp((int)round(s1), 0, 255) - 128;
    int q2 = clamp((int)round(s2), 0, 255) - 128;
    int q3 = clamp((int)round(s3), 0, 255) - 128;
    return (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8) | ((uint(q2) & 0xFFu) << 16) | ((uint(q3) & 0xFFu) << 24);
}

float4 unpack_h4(uint2 raw) {
    return float4(f16tof32(raw.x & 0xFFFFu), f16tof32(raw.x >> 16),
                  f16tof32(raw.y & 0xFFFFu), f16tof32(raw.y >> 16));
}

uint f32_to_f16_rn(float f) {
    uint u = asuint(f);
    uint abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x38800000u && abs_u < 0x477FE000u) {
        u += 0x00000FFFu + ((u >> 13) & 1u);
    }
    return f32tof16(asfloat(u)) & 0xFFFFu;
}

uint pack_h2(float a, float b) {
    return f32_to_f16_rn(a) | (f32_to_f16_rn(b) << 16);
}

float4 load_f4_mode(ByteAddressBuffer buf, uint elemOffset, uint isFp16) {
    if (isFp16 != 0u) {
        return unpack_h4(buf.Load2(elemOffset * 2u));
    } else {
        return asfloat(buf.Load4(elemOffset * 4u));
    }
}

uint gpu_scale_lookup(float s, ByteAddressBuffer tbl) {
    if (s <= asfloat(tbl.Load(0u))) return 0u;
    if (s >  asfloat(tbl.Load(58u * 4u))) return 59u;
    int lo = 0, hi = 59;
    [unroll] for (int it = 0; it < 6; ++it) {
        int mid = (lo + hi) >> 1;
        if (s > asfloat(tbl.Load(uint(mid) * 4u))) lo = mid + 1;
        else hi = mid;
    }
    return uint(lo);
}

// Shared root constants (12 uints = b0) & raw buffers (t0..t8, u0..u2)
cbuffer RootParams : register(b0) {
    uint P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11;
};

ByteAddressBuffer   S0 : register(t0);
ByteAddressBuffer   S1 : register(t1);
ByteAddressBuffer   S2 : register(t2);
ByteAddressBuffer   S3 : register(t3);
ByteAddressBuffer   S4 : register(t4);
ByteAddressBuffer   S5 : register(t5);
ByteAddressBuffer   S6 : register(t6);
ByteAddressBuffer   S7 : register(t7);
ByteAddressBuffer   S8 : register(t8);

RWByteAddressBuffer U0 : register(u0);
RWByteAddressBuffer U1 : register(u1);
RWByteAddressBuffer U2 : register(u2);

// ============================================================================
// 1. Wave-Agnostic Single-Pass Per-Pixel Quantization (FP32 & FP16)
// ============================================================================
groupshared float gs_qmin[32];
groupshared float gs_qmax[32];

// 64-thread group per row (K_in <= 512 -> <= 2 float4/thread, 100% single pass, minimal idle threads on iGPUs!)
// P0=M, P1=K_in, P2=K_pad4, P3=isFp16
[numthreads(64, 1, 1)]
void cs_quant_act_64(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID) {
    uint m = gid.x;
    if (m >= P0) return;
    uint t = tid3.x;
    uint K4 = P1 >> 2;
    uint rowElem = m * P1;

    float4 r0 = 0, r1 = 0;
    float lmin = 3.402823466e+38f, lmax = -3.402823466e+38f;
    if (t < K4) {
        r0 = load_f4_mode(S0, rowElem + t * 4u, P3);
        lmin = min(min(r0.x, r0.y), min(r0.z, r0.w));
        lmax = max(max(r0.x, r0.y), max(r0.z, r0.w));
    }
    if (t + 64u < K4) {
        r1 = load_f4_mode(S0, rowElem + (t + 64u) * 4u, P3);
        lmin = min(lmin, min(min(r1.x, r1.y), min(r1.z, r1.w)));
        lmax = max(lmax, max(max(r1.x, r1.y), max(r1.z, r1.w)));
    }

    float wmin = WaveActiveMin(lmin), wmax = WaveActiveMax(lmax);
    uint wSz = WaveGetLaneCount();
    uint nWaves = 64u / wSz;
    if (WaveIsFirstLane()) {
        uint wid = t / wSz;
        gs_qmin[wid] = wmin;
        gs_qmax[wid] = wmax;
    }
    GroupMemoryBarrierWithGroupSync();

    precise float xmin = gs_qmin[0], xmax = gs_qmax[0];
    for (uint w = 1u; w < nWaves; ++w) {
        xmin = min(xmin, gs_qmin[w]);
        xmax = max(xmax, gs_qmax[w]);
    }
    precise float sc, inv_sc, center;
    det_quant_scales(xmin, xmax, sc, inv_sc, center);
    if (t == 0u) {
        U1.Store(m * 4u, asuint(sc));
        U2.Store(m * 4u, asuint(center));
    }

    uint outByte = m * P2 * 4u;
    if (t < P2)       U0.Store(outByte + t * 4u,        (t < K4)       ? quant_f4_to_u32(r0, xmin, inv_sc) : 0u);
    if (t + 64u < P2) U0.Store(outByte + (t + 64u) * 4u,(t + 64u < K4) ? quant_f4_to_u32(r1, xmin, inv_sc) : 0u);
}

// 256-thread group per row (K_in <= 3072 -> <= 3 float4/thread, 100% single pass; general fallback for larger K!)
[numthreads(256, 1, 1)]
void cs_quant_act_256(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID) {
    uint m = gid.x;
    if (m >= P0) return;
    uint t = tid3.x;
    uint K4 = P1 >> 2;
    uint rowElem = m * P1;

    float4 r0 = 0, r1 = 0, r2 = 0;
    float lmin = 3.402823466e+38f, lmax = -3.402823466e+38f;
    bool singlePass = (K4 <= 768u);
    if (singlePass) {
        if (t < K4) {
            r0 = load_f4_mode(S0, rowElem + t * 4u, P3);
            lmin = min(min(r0.x, r0.y), min(r0.z, r0.w));
            lmax = max(max(r0.x, r0.y), max(r0.z, r0.w));
        }
        if (t + 256u < K4) {
            r1 = load_f4_mode(S0, rowElem + (t + 256u) * 4u, P3);
            lmin = min(lmin, min(min(r1.x, r1.y), min(r1.z, r1.w)));
            lmax = max(lmax, max(max(r1.x, r1.y), max(r1.z, r1.w)));
        }
        if (t + 512u < K4) {
            r2 = load_f4_mode(S0, rowElem + (t + 512u) * 4u, P3);
            lmin = min(lmin, min(min(r2.x, r2.y), min(r2.z, r2.w)));
            lmax = max(lmax, max(max(r2.x, r2.y), max(r2.z, r2.w)));
        }
    } else {
        for (uint k = t; k < K4; k += 256u) {
            float4 v = load_f4_mode(S0, rowElem + k * 4u, P3);
            lmin = min(lmin, min(min(v.x, v.y), min(v.z, v.w)));
            lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
        }
    }

    float wmin = WaveActiveMin(lmin), wmax = WaveActiveMax(lmax);
    uint wSz = WaveGetLaneCount();
    uint nWaves = 256u / wSz;
    if (WaveIsFirstLane()) {
        uint wid = t / wSz;
        gs_qmin[wid] = wmin;
        gs_qmax[wid] = wmax;
    }
    GroupMemoryBarrierWithGroupSync();

    precise float xmin = gs_qmin[0], xmax = gs_qmax[0];
    for (uint w = 1u; w < nWaves; ++w) {
        xmin = min(xmin, gs_qmin[w]);
        xmax = max(xmax, gs_qmax[w]);
    }
    precise float sc, inv_sc, center;
    det_quant_scales(xmin, xmax, sc, inv_sc, center);
    if (t == 0u) {
        U1.Store(m * 4u, asuint(sc));
        U2.Store(m * 4u, asuint(center));
    }

    uint outByte = m * P2 * 4u;
    if (singlePass) {
        if (t < P2)        U0.Store(outByte + t * 4u,         (t < K4)        ? quant_f4_to_u32(r0, xmin, inv_sc) : 0u);
        if (t + 256u < P2) U0.Store(outByte + (t + 256u) * 4u,(t + 256u < K4) ? quant_f4_to_u32(r1, xmin, inv_sc) : 0u);
        if (t + 512u < P2) U0.Store(outByte + (t + 512u) * 4u,(t + 512u < K4) ? quant_f4_to_u32(r2, xmin, inv_sc) : 0u);
    } else {
        for (uint k = t; k < P2; k += 256u) {
            uint pk = (k < K4) ? quant_f4_to_u32(load_f4_mode(S0, rowElem + k * 4u, P3), xmin, inv_sc) : 0u;
            U0.Store(outByte + k * 4u, pk);
        }
    }
}

// ============================================================================
// 2. High-Throughput Vectorized uint4 Register-Prefetched INT8 GEMM (128x128 & 64x64)
//    P0=M, P1=N, P2=K4 (K/4), P3=flags (bit0:LReLU, bit1:+Res, bit2:*Adapt, bit3:FP16 out/res),
//    P4=outStride, P5=outOffset
//    S0=A(i8), S1=B(i8), S2=ASc, S3=AMn, S4=BSc, S5=BSumS, S6=Bias, S7=Res, S8=Adapt, U0=Out
// ============================================================================
groupshared uint sA128[128][17];
groupshared uint sB128[128][17];

[numthreads(16, 16, 1)]
void cs_gemm_i8_128(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint rowBase = gid.y * 128u;
    uint colBase = gid.x * 128u;
    uint ty = tid.y, tx = tid.x;
    uint lin = ty * 16u + tx;

    int acc[8][8];
    [unroll] for (uint i = 0; i < 8; ++i)
        [unroll] for (uint j = 0; j < 8; ++j) acc[i][j] = 0;

    // 256 threads load 128x64B (= 512 uint4s): each thread does ONLY 2 Load4 for A and 2 Load4 for B!
    uint ldR = lin >> 2;   // 0..63
    uint ldC = lin & 3u;   // 0..3 (16-byte chunk -> 4 uint32s along K4)
    uint Kbytes = P2 * 4u;
    uint gr0 = rowBase + ldR, gr1 = gr0 + 64u;
    uint gc0 = colBase + ldR, gc1 = gc0 + 64u;

    uint numTiles = (P2 + 15u) >> 4;
    uint4 pA0 = 0, pA1 = 0, pB0 = 0, pB1 = 0;
    if (numTiles > 0u) {
        uint kb = ldC * 16u;
        if (kb < Kbytes) {
            if (gr0 < P0) pA0 = S0.Load4(gr0 * Kbytes + kb);
            if (gr1 < P0) pA1 = S0.Load4(gr1 * Kbytes + kb);
            if (gc0 < P1) pB0 = S1.Load4(gc0 * Kbytes + kb);
            if (gc1 < P1) pB1 = S1.Load4(gc1 * Kbytes + kb);
        }
    }

    for (uint kt = 0u; kt < numTiles; ++kt) {
        uint k0 = ldC * 4u;
        sA128[ldR][k0+0] = pA0.x; sA128[ldR][k0+1] = pA0.y; sA128[ldR][k0+2] = pA0.z; sA128[ldR][k0+3] = pA0.w;
        sA128[ldR+64u][k0+0] = pA1.x; sA128[ldR+64u][k0+1] = pA1.y; sA128[ldR+64u][k0+2] = pA1.z; sA128[ldR+64u][k0+3] = pA1.w;
        sB128[ldR][k0+0] = pB0.x; sB128[ldR][k0+1] = pB0.y; sB128[ldR][k0+2] = pB0.z; sB128[ldR][k0+3] = pB0.w;
        sB128[ldR+64u][k0+0] = pB1.x; sB128[ldR+64u][k0+1] = pB1.y; sB128[ldR+64u][k0+2] = pB1.z; sB128[ldR+64u][k0+3] = pB1.w;
        GroupMemoryBarrierWithGroupSync();

        // Prefetch NEXT tile into registers while computing current tile (latency hiding!)
        if (kt + 1u < numTiles) {
            uint kb = (kt + 1u) * 64u + ldC * 16u;
            pA0 = 0; pA1 = 0; pB0 = 0; pB1 = 0;
            if (kb < Kbytes) {
                if (gr0 < P0) pA0 = S0.Load4(gr0 * Kbytes + kb);
                if (gr1 < P0) pA1 = S0.Load4(gr1 * Kbytes + kb);
                if (gc0 < P1) pB0 = S1.Load4(gc0 * Kbytes + kb);
                if (gc1 < P1) pB1 = S1.Load4(gc1 * Kbytes + kb);
            }
        }

        [unroll] for (uint k = 0u; k < 16u; ++k) {
            uint a[8], b[8];
            [unroll] for (uint i = 0u; i < 8u; ++i) a[i] = sA128[ty + i * 16u][k];
            [unroll] for (uint j = 0u; j < 4u; ++j) {
                uint c = tx * 2u + j * 32u;
                b[j * 2u + 0u] = sB128[c + 0u][k];
                b[j * 2u + 1u] = sB128[c + 1u][k];
            }
            [unroll] for (uint i = 0u; i < 8u; ++i)
                [unroll] for (uint j = 0u; j < 8u; ++j)
                    acc[i][j] = dot4add_i8packed(a[i], b[j], acc[i][j]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint stride = (P4 > 0u) ? P4 : P1;
    float2 bSc[4], bSm[4], bi[4], adp[4];
    [unroll] for (uint j = 0u; j < 4u; ++j) {
        uint gc = colBase + tx * 2u + j * 32u;
        if (gc + 1u < P1) {
            bSc[j] = asfloat(S4.Load2(gc * 4u));
            bSm[j] = asfloat(S5.Load2(gc * 4u));
            bi[j]  = asfloat(S6.Load2(gc * 4u));
            adp[j] = ((P3 & 4u) != 0u) ? asfloat(S8.Load2(gc * 4u)) : float2(1.0f, 1.0f);
        } else { bSc[j] = 0; bSm[j] = 0; bi[j] = 0; adp[j] = float2(1.0f, 1.0f); }
    }

    [unroll] for (uint i = 0u; i < 8u; ++i) {
        uint gr = rowBase + ty + i * 16u;
        if (gr < P0) {
            precise float aSc = asfloat(S2.Load(gr * 4u));
            precise float aMn = asfloat(S3.Load(gr * 4u));
            [unroll] for (uint j = 0u; j < 4u; ++j) {
                uint gc = colBase + tx * 2u + j * 32u;
                if (gc + 1u < P1) {
                    precise float t00 = float(acc[i][j*2u+0u]) * aSc;
                    precise float t01 = t00 * bSc[j].x;
                    precise float t02 = aMn * bSm[j].x;
                    precise float t03 = t01 + t02;
                    precise float v0  = t03 + bi[j].x;

                    precise float t10 = float(acc[i][j*2u+1u]) * aSc;
                    precise float t11 = t10 * bSc[j].y;
                    precise float t12 = aMn * bSm[j].y;
                    precise float t13 = t11 + t12;
                    precise float v1  = t13 + bi[j].y;

                    if ((P3 & 1u) != 0u) {
                        if (v0 < 0.0f) v0 = v0 * 0.01f;
                        if (v1 < 0.0f) v1 = v1 * 0.01f;
                    }
                    uint oi = gr * stride + P5 + gc;
                    if ((P3 & 8u) != 0u) {
                        if ((P3 & 2u) != 0u) {
                            uint rh = S7.Load(oi * 2u);
                            v0 = v0 + f16tof32(rh & 0xFFFFu);
                            v1 = v1 + f16tof32(rh >> 16);
                        }
                        if ((P3 & 4u) != 0u) { v0 = v0 * adp[j].x; v1 = v1 * adp[j].y; }
                        U0.Store(oi * 2u, pack_h2(v0, v1));
                    } else {
                        if ((P3 & 2u) != 0u) {
                            float2 rv = asfloat(S7.Load2(oi * 4u));
                            v0 = v0 + rv.x;
                            v1 = v1 + rv.y;
                        }
                        if ((P3 & 4u) != 0u) { v0 = v0 * adp[j].x; v1 = v1 * adp[j].y; }
                        U0.Store2(oi * 4u, asuint(float2(v0, v1)));
                    }
                }
            }
        }
    }
}

// 64x64 INT8 GEMM (128 threads = 8x16, ONLY 8.7 KB LDS -> high occupancy on Intel/AMD iGPUs & small N/M!)
// Each thread owns 4 adjacent column PAIRS (tx*2 + 0, tx*2 + 1) -> supports BOTH FP32 Store2 AND FP16 packed Store!
groupshared uint sA64[64][17];
groupshared uint sB64[64][17];

[numthreads(8, 16, 1)]
void cs_gemm_i8_64(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    // tid.x in 0..7 (8 col-pair lanes -> 8 * 8 = 64 cols), tid.y in 0..15 (16 row lanes -> 4 * 16 = 64 rows)
    uint rowBase = gid.y * 64u;
    uint colBase = gid.x * 64u;
    uint ty = tid.y, tx = tid.x;
    uint lin = ty * 8u + tx; // 0..127

    int acc[4][8]; // 4 rows x 8 cols (4 col pairs!)
    [unroll] for (uint i = 0; i < 4; ++i)
        [unroll] for (uint j = 0; j < 8; ++j) acc[i][j] = 0;

    uint ldR = lin >> 2;   // 0..31
    uint ldC = lin & 3u;   // 0..3
    uint Kbytes = P2 * 4u;
    uint gr0 = rowBase + ldR, gr1 = gr0 + 32u;
    uint gc0 = colBase + ldR, gc1 = gc0 + 32u;

    uint numTiles = (P2 + 15u) >> 4;
    uint4 pA0 = 0, pA1 = 0, pB0 = 0, pB1 = 0;
    if (numTiles > 0u) {
        uint kb = ldC * 16u;
        if (kb < Kbytes) {
            if (gr0 < P0) pA0 = S0.Load4(gr0 * Kbytes + kb);
            if (gr1 < P0) pA1 = S0.Load4(gr1 * Kbytes + kb);
            if (gc0 < P1) pB0 = S1.Load4(gc0 * Kbytes + kb);
            if (gc1 < P1) pB1 = S1.Load4(gc1 * Kbytes + kb);
        }
    }

    for (uint kt = 0u; kt < numTiles; ++kt) {
        uint k0 = ldC * 4u;
        sA64[ldR][k0+0] = pA0.x; sA64[ldR][k0+1] = pA0.y; sA64[ldR][k0+2] = pA0.z; sA64[ldR][k0+3] = pA0.w;
        sA64[ldR+32u][k0+0] = pA1.x; sA64[ldR+32u][k0+1] = pA1.y; sA64[ldR+32u][k0+2] = pA1.z; sA64[ldR+32u][k0+3] = pA1.w;
        sB64[ldR][k0+0] = pB0.x; sB64[ldR][k0+1] = pB0.y; sB64[ldR][k0+2] = pB0.z; sB64[ldR][k0+3] = pB0.w;
        sB64[ldR+32u][k0+0] = pB1.x; sB64[ldR+32u][k0+1] = pB1.y; sB64[ldR+32u][k0+2] = pB1.z; sB64[ldR+32u][k0+3] = pB1.w;
        GroupMemoryBarrierWithGroupSync();

        if (kt + 1u < numTiles) {
            uint kb = (kt + 1u) * 64u + ldC * 16u;
            pA0 = 0; pA1 = 0; pB0 = 0; pB1 = 0;
            if (kb < Kbytes) {
                if (gr0 < P0) pA0 = S0.Load4(gr0 * Kbytes + kb);
                if (gr1 < P0) pA1 = S0.Load4(gr1 * Kbytes + kb);
                if (gc0 < P1) pB0 = S1.Load4(gc0 * Kbytes + kb);
                if (gc1 < P1) pB1 = S1.Load4(gc1 * Kbytes + kb);
            }
        }

        [unroll] for (uint k = 0u; k < 16u; ++k) {
            uint a[4], b[8];
            [unroll] for (uint i = 0u; i < 4u; ++i) a[i] = sA64[ty + i * 16u][k];
            [unroll] for (uint j = 0u; j < 4u; ++j) {
                uint c = tx * 2u + j * 16u;
                b[j * 2u + 0u] = sB64[c + 0u][k];
                b[j * 2u + 1u] = sB64[c + 1u][k];
            }
            [unroll] for (uint i = 0u; i < 4u; ++i)
                [unroll] for (uint j = 0u; j < 8u; ++j)
                    acc[i][j] = dot4add_i8packed(a[i], b[j], acc[i][j]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint stride = (P4 > 0u) ? P4 : P1;
    float2 bSc[4], bSm[4], bi[4], adp[4];
    [unroll] for (uint j = 0u; j < 4u; ++j) {
        uint gc = colBase + tx * 2u + j * 16u;
        if (gc + 1u < P1) {
            bSc[j] = asfloat(S4.Load2(gc * 4u));
            bSm[j] = asfloat(S5.Load2(gc * 4u));
            bi[j]  = asfloat(S6.Load2(gc * 4u));
            adp[j] = ((P3 & 4u) != 0u) ? asfloat(S8.Load2(gc * 4u)) : float2(1.0f, 1.0f);
        } else { bSc[j] = 0; bSm[j] = 0; bi[j] = 0; adp[j] = float2(1.0f, 1.0f); }
    }

    [unroll] for (uint i = 0u; i < 4u; ++i) {
        uint gr = rowBase + ty + i * 16u;
        if (gr < P0) {
            precise float aSc = asfloat(S2.Load(gr * 4u));
            precise float aMn = asfloat(S3.Load(gr * 4u));
            [unroll] for (uint j = 0u; j < 4u; ++j) {
                uint gc = colBase + tx * 2u + j * 16u;
                if (gc + 1u < P1) {
                    precise float t00 = float(acc[i][j*2u+0u]) * aSc;
                    precise float t01 = t00 * bSc[j].x;
                    precise float t02 = aMn * bSm[j].x;
                    precise float t03 = t01 + t02;
                    precise float v0  = t03 + bi[j].x;

                    precise float t10 = float(acc[i][j*2u+1u]) * aSc;
                    precise float t11 = t10 * bSc[j].y;
                    precise float t12 = aMn * bSm[j].y;
                    precise float t13 = t11 + t12;
                    precise float v1  = t13 + bi[j].y;
                    if ((P3 & 1u) != 0u) {
                        if (v0 < 0.0f) v0 = v0 * 0.01f;
                        if (v1 < 0.0f) v1 = v1 * 0.01f;
                    }
                    uint oi = gr * stride + P5 + gc;
                    if ((P3 & 8u) != 0u) {
                        if ((P3 & 2u) != 0u) {
                            uint rh = S7.Load(oi * 2u);
                            v0 = v0 + f16tof32(rh & 0xFFFFu);
                            v1 = v1 + f16tof32(rh >> 16);
                        }
                        if ((P3 & 4u) != 0u) { v0 = v0 * adp[j].x; v1 = v1 * adp[j].y; }
                        U0.Store(oi * 2u, pack_h2(v0, v1));
                    } else {
                        if ((P3 & 2u) != 0u) {
                            float2 rv = asfloat(S7.Load2(oi * 4u));
                            v0 = v0 + rv.x;
                            v1 = v1 + rv.y;
                        }
                        if ((P3 & 4u) != 0u) { v0 = v0 * adp[j].x; v1 = v1 * adp[j].y; }
                        U0.Store2(oi * 4u, asuint(float2(v0, v1)));
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. Fused Single-Pass Data-Movement + Quantization Shaders (FP32 & FP16)
// ============================================================================

// Fused im2col(3x3, N1) + quant_act: 64 threads per pixel (for N1<=96 -> <=4 float4/thread, 100% single pass!)
// P0=H, P1=W, P2=C, P3=N1, P4=K_pad4, P5=y0, P6=rows, P7=isFp16
[numthreads(64, 1, 1)]
void cs_im2col_quant_pconv(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID) {
    uint m = gid.x;
    uint M = P6 * P1;
    if (m >= M) return;
    uint t = tid3.x;
    int y = int(P5 + m / P1);
    int x = int(m % P1);
    uint N1_4 = P3 >> 2;
    uint total_f4 = 9u * N1_4;

    float4 reg[4];
    float lmin = 3.402823466e+38f, lmax = -3.402823466e+38f;
    bool singlePass = (total_f4 <= 256u);
    if (singlePass) {
        [unroll] for (uint r = 0u; r < 4u; ++r) {
            uint i = t + r * 64u;
            float4 v = 0;
            if (i < total_f4) {
                uint kidx = i / N1_4;
                uint c4 = i - kidx * N1_4;
                int iy = y + int(kidx / 3u) - 1;
                int ix = x + int(kidx % 3u) - 1;
                if (iy >= 0 && iy < int(P0) && ix >= 0 && ix < int(P1)) {
                    v = load_f4_mode(S0, (uint(iy) * P1 + uint(ix)) * P2 + c4 * 4u, P7);
                }
                lmin = min(lmin, min(min(v.x, v.y), min(v.z, v.w)));
                lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
            }
            reg[r] = v;
        }
    } else {
        for (uint i = t; i < total_f4; i += 64u) {
            uint kidx = i / N1_4, c4 = i - kidx * N1_4;
            int iy = y + int(kidx / 3u) - 1, ix = x + int(kidx % 3u) - 1;
            float4 v = 0;
            if (iy >= 0 && iy < int(P0) && ix >= 0 && ix < int(P1))
                v = load_f4_mode(S0, (uint(iy) * P1 + uint(ix)) * P2 + c4 * 4u, P7);
            lmin = min(lmin, min(min(v.x, v.y), min(v.z, v.w)));
            lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
        }
    }

    float wmin = WaveActiveMin(lmin), wmax = WaveActiveMax(lmax);
    uint wSz = WaveGetLaneCount(), nWaves = 64u / wSz;
    if (WaveIsFirstLane()) { gs_qmin[t / wSz] = wmin; gs_qmax[t / wSz] = wmax; }
    GroupMemoryBarrierWithGroupSync();
    precise float xmin = gs_qmin[0], xmax = gs_qmax[0];
    for (uint w = 1u; w < nWaves; ++w) { xmin = min(xmin, gs_qmin[w]); xmax = max(xmax, gs_qmax[w]); }
    precise float sc, inv_sc, center;
    det_quant_scales(xmin, xmax, sc, inv_sc, center);
    if (t == 0u) { U1.Store(m * 4u, asuint(sc)); U2.Store(m * 4u, asuint(center)); }

    uint outByte = m * P4 * 4u;
    if (singlePass) {
        [unroll] for (uint r = 0u; r < 4u; ++r) {
            uint i = t + r * 64u;
            if (i < P4) U0.Store(outByte + i * 4u, (i < total_f4) ? quant_f4_to_u32(reg[r], xmin, inv_sc) : 0u);
        }
    } else {
        for (uint i = t; i < P4; i += 64u) {
            uint pk = 0u;
            if (i < total_f4) {
                uint kidx = i / N1_4, c4 = i - kidx * N1_4;
                int iy = y + int(kidx / 3u) - 1, ix = x + int(kidx % 3u) - 1;
                float4 v = 0;
                if (iy >= 0 && iy < int(P0) && ix >= 0 && ix < int(P1))
                    v = load_f4_mode(S0, (uint(iy) * P1 + uint(ix)) * P2 + c4 * 4u, P7);
                pk = quant_f4_to_u32(v, xmin, inv_sc);
            }
            U0.Store(outByte + i * 4u, pk);
        }
    }
}

// Fused merge [PconvOut[0..N1-1], X[N1..C-1]] + quant_act (ZERO copy x -> tmp1!)
// P0=M, P1=C, P2=N1, P3=isFp16, P4=m0_offset_elems_n1, P5=m0_offset_elems_x
[numthreads(64, 1, 1)]
void cs_merge_quant_pconv(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID) {
    uint m = gid.x;
    if (m >= P0) return;
    uint t = tid3.x;
    uint C4 = P1 >> 2, N1_4 = P2 >> 2;
    uint pBase = P4 + m * P2;
    uint xBase = P5 + m * P1;

    float4 reg[3]; // C<=640 -> C4<=160 -> <= 3 float4/thread!
    float lmin = 3.402823466e+38f, lmax = -3.402823466e+38f;
    [unroll] for (uint r = 0u; r < 3u; ++r) {
        uint k = t + r * 64u;
        float4 v = 0;
        if (k < C4) {
            v = (k < N1_4) ? load_f4_mode(S0, pBase + k * 4u, P3) : load_f4_mode(S1, xBase + k * 4u, P3);
            lmin = min(lmin, min(min(v.x, v.y), min(v.z, v.w)));
            lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
        }
        reg[r] = v;
    }

    float wmin = WaveActiveMin(lmin), wmax = WaveActiveMax(lmax);
    uint wSz = WaveGetLaneCount(), nWaves = 64u / wSz;
    if (WaveIsFirstLane()) { gs_qmin[t / wSz] = wmin; gs_qmax[t / wSz] = wmax; }
    GroupMemoryBarrierWithGroupSync();
    precise float xmin = gs_qmin[0], xmax = gs_qmax[0];
    for (uint w = 1u; w < nWaves; ++w) { xmin = min(xmin, gs_qmin[w]); xmax = max(xmax, gs_qmax[w]); }
    precise float sc, inv_sc, center;
    det_quant_scales(xmin, xmax, sc, inv_sc, center);
    if (t == 0u) { U1.Store(m * 4u, asuint(sc)); U2.Store(m * 4u, asuint(center)); }

    uint outByte = m * C4 * 4u;
    [unroll] for (uint r = 0u; r < 3u; ++r) {
        uint k = t + r * 64u;
        if (k < C4) U0.Store(outByte + k * 4u, quant_f4_to_u32(reg[r], xmin, inv_sc));
    }
}

// Fused pack_2x2 + quant_act (ZERO float pack_buf in conv2x2_down!)
// P0=H, P1=W, P2=C, P3=isFp16
[numthreads(256, 1, 1)]
void cs_pack2x2_quant(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID) {
    uint Ho = P0 >> 1, Wo = P1 >> 1;
    uint m = gid.x;
    if (m >= Ho * Wo) return;
    uint yo = m / Wo, xo = m % Wo;
    uint t = tid3.x;
    uint C4 = P2 >> 2, K4 = 4u * C4;

    float4 reg[2];
    float lmin = 3.402823466e+38f, lmax = -3.402823466e+38f;
    [unroll] for (uint r = 0u; r < 2u; ++r) {
        uint k = t + r * 256u;
        float4 v = 0;
        if (k < K4) {
            uint sub = k / C4, c4 = k - sub * C4;
            uint sy = yo * 2u + (sub >> 1), sx = xo * 2u + (sub & 1u);
            v = load_f4_mode(S0, (sy * P1 + sx) * P2 + c4 * 4u, P3);
            lmin = min(lmin, min(min(v.x, v.y), min(v.z, v.w)));
            lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
        }
        reg[r] = v;
    }

    float wmin = WaveActiveMin(lmin), wmax = WaveActiveMax(lmax);
    uint wSz = WaveGetLaneCount(), nWaves = 256u / wSz;
    if (WaveIsFirstLane()) { gs_qmin[t / wSz] = wmin; gs_qmax[t / wSz] = wmax; }
    GroupMemoryBarrierWithGroupSync();
    precise float xmin = gs_qmin[0], xmax = gs_qmax[0];
    for (uint w = 1u; w < nWaves; ++w) { xmin = min(xmin, gs_qmin[w]); xmax = max(xmax, gs_qmax[w]); }
    precise float sc, inv_sc, center;
    det_quant_scales(xmin, xmax, sc, inv_sc, center);
    if (t == 0u) { U1.Store(m * 4u, asuint(sc)); U2.Store(m * 4u, asuint(center)); }

    uint outByte = m * K4 * 4u;
    [unroll] for (uint r = 0u; r < 2u; ++r) {
        uint k = t + r * 256u;
        if (k < K4) U0.Store(outByte + k * 4u, quant_f4_to_u32(reg[r], xmin, inv_sc));
    }
}

// Vectorized unpack_2x2 (FP32 float4 OR FP16 uint2)
// P0=H, P1=W, P2=C, P3=isFp16
[numthreads(256, 1, 1)]
void cs_unpack_2x2(uint3 dtid : SV_DispatchThreadID) {
    uint C4 = P2 >> 2;
    uint total = P0 * P1 * 4u * C4;
    uint idx = dtid.x;
    if (idx >= total) return;
    uint c4 = idx % C4, rem = idx / C4;
    uint sub = rem & 3u, pix = rem >> 2;
    uint y = pix / P1, x = pix % P1, Wo = P1 * 2u;
    uint dstIdx = ((y * 2u + (sub >> 1)) * Wo + (x * 2u + (sub & 1u))) * C4 + c4;
    if (P3 != 0u) U0.Store2(dstIdx * 8u,  S0.Load2(idx * 8u));
    else          U0.Store4(dstIdx * 16u, S0.Load4(idx * 16u));
}

// Fused concat_960(ctx640, yhat320) + quant_act (ZERO p960 float buffer!)
// P0=M
[numthreads(256, 1, 1)]
void cs_concat960_quant(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID) {
    uint m = gid.x;
    if (m >= P0) return;
    uint t = tid3.x;

    float4 v = 0;
    float lmin = 3.402823466e+38f, lmax = -3.402823466e+38f;
    if (t < 240u) {
        if (t < 160u) v = asfloat(S0.Load4((m * 640u + t * 4u) * 4u));
        else          v = asfloat(S1.Load4((m * 320u + (t - 160u) * 4u) * 4u));
        lmin = min(min(v.x, v.y), min(v.z, v.w));
        lmax = max(max(v.x, v.y), max(v.z, v.w));
    }

    float wmin = WaveActiveMin(lmin), wmax = WaveActiveMax(lmax);
    uint wSz = WaveGetLaneCount(), nWaves = 256u / wSz;
    if (WaveIsFirstLane()) { gs_qmin[t / wSz] = wmin; gs_qmax[t / wSz] = wmax; }
    GroupMemoryBarrierWithGroupSync();
    precise float xmin = gs_qmin[0], xmax = gs_qmax[0];
    for (uint w = 1u; w < nWaves; ++w) { xmin = min(xmin, gs_qmin[w]); xmax = max(xmax, gs_qmax[w]); }
    precise float sc, inv_sc, center;
    det_quant_scales(xmin, xmax, sc, inv_sc, center);
    if (t == 0u) { U1.Store(m * 4u, asuint(sc)); U2.Store(m * 4u, asuint(center)); }
    if (t < 240u) U0.Store((m * 240u + t) * 4u, quant_f4_to_u32(v, xmin, inv_sc));
}

// FUSED 8-PIXEL HORIZONTAL SLIDING-WINDOW DWConv3x3(C=960) + quant_act (3x less VRAM reads, 8x fewer weight loads!)
// Dispatch: ((W + 7)/8, H, 1), numthreads(256, 1, 1) — 240 active threads x float4 = 960 ch, bit-exact 9-tap order!
// P0=H, P1=W
[numthreads(256, 1, 1)]
void cs_dwconv3x3_quant_960(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID) {
    int y = int(gid.y);
    int x0 = int(gid.x * 8u);
    if (y >= int(P0) || x0 >= int(P1)) return;
    uint t = tid3.x;
    bool active = (t < 240u);

    float4 w[9];
    float4 bias = 0;
    float4 tL = 0, tM = 0, tR = 0;
    float4 mL = 0, mM = 0, mR = 0;
    float4 bL = 0, bM = 0, bR = 0;

    bool hasTop = (y > 0);
    bool hasBot = (y + 1 < int(P0));
    uint rowStride = P1 * 240u;
    uint topRow = uint(max(y - 1, 0)) * rowStride;
    uint midRow = uint(y) * rowStride;
    uint botRow = uint(min(y + 1, int(P0) - 1)) * rowStride;

    if (active) {
        bias = asfloat(S2.Load4(t * 16u));
        [unroll] for (uint k = 0u; k < 9u; ++k) w[k] = asfloat(S1.Load4((k * 240u + t) * 16u));

        if (x0 - 1 >= 0) {
            uint cOff = uint(x0 - 1) * 240u + t;
            if (hasTop) tL = asfloat(S0.Load4((topRow + cOff) * 16u));
            mL = asfloat(S0.Load4((midRow + cOff) * 16u));
            if (hasBot) bL = asfloat(S0.Load4((botRow + cOff) * 16u));
        }
        {
            uint cOff = uint(x0) * 240u + t;
            if (hasTop) tM = asfloat(S0.Load4((topRow + cOff) * 16u));
            mM = asfloat(S0.Load4((midRow + cOff) * 16u));
            if (hasBot) bM = asfloat(S0.Load4((botRow + cOff) * 16u));
        }
    }

    uint wSz = WaveGetLaneCount();
    uint nWaves = 256u / wSz;
    uint wid = t / wSz;

    for (int px = 0; px < 8; ++px) {
        int x = x0 + px;
        if (x >= int(P1)) break;

        if (active) {
            if (x + 1 < int(P1)) {
                uint cOff = uint(x + 1) * 240u + t;
                tR = hasTop ? asfloat(S0.Load4((topRow + cOff) * 16u)) : float4(0, 0, 0, 0);
                mR = asfloat(S0.Load4((midRow + cOff) * 16u));
                bR = hasBot ? asfloat(S0.Load4((botRow + cOff) * 16u)) : float4(0, 0, 0, 0);
            } else {
                tR = 0; mR = 0; bR = 0;
            }
        }

        precise float4 acc = bias;
        float lmin = 3.402823466e+38f, lmax = -3.402823466e+38f;
        if (active) {
            if (hasTop) {
                if (x > 0)          { precise float4 p = tL * w[0]; acc = acc + p; }
                                    { precise float4 p = tM * w[1]; acc = acc + p; }
                if (x + 1 < int(P1)){ precise float4 p = tR * w[2]; acc = acc + p; }
            }
            {
                if (x > 0)          { precise float4 p = mL * w[3]; acc = acc + p; }
                                    { precise float4 p = mM * w[4]; acc = acc + p; }
                if (x + 1 < int(P1)){ precise float4 p = mR * w[5]; acc = acc + p; }
            }
            if (hasBot) {
                if (x > 0)          { precise float4 p = bL * w[6]; acc = acc + p; }
                                    { precise float4 p = bM * w[7]; acc = acc + p; }
                if (x + 1 < int(P1)){ precise float4 p = bR * w[8]; acc = acc + p; }
            }
            lmin = min(min(acc.x, acc.y), min(acc.z, acc.w));
            lmax = max(max(acc.x, acc.y), max(acc.z, acc.w));
        }

        float wmin = WaveActiveMin(lmin), wmax = WaveActiveMax(lmax);
        if (WaveIsFirstLane()) { gs_qmin[wid] = wmin; gs_qmax[wid] = wmax; }
        GroupMemoryBarrierWithGroupSync();

        precise float xmin = gs_qmin[0], xmax = gs_qmax[0];
        for (uint wi = 1u; wi < nWaves; ++wi) { xmin = min(xmin, gs_qmin[wi]); xmax = max(xmax, gs_qmax[wi]); }
        precise float sc, inv_sc, center;
        det_quant_scales(xmin, xmax, sc, inv_sc, center);
        uint m = uint(y) * P1 + uint(x);
        if (t == 0u) { U1.Store(m * 4u, asuint(sc)); U2.Store(m * 4u, asuint(center)); }
        if (active)  { U0.Store((m * 240u + t) * 4u, quant_f4_to_u32(acc, xmin, inv_sc)); }

        // Slide window left by 1 pixel (register-only, 0 VRAM reads!)
        tL = tM; tM = tR;
        mL = mM; mM = mR;
        bL = bM; bM = bR;
        GroupMemoryBarrierWithGroupSync();
    }
}

// ============================================================================
// 4. Fused GPU RGB Input & Output Transform Shaders (FP16 intermediate!)
// ============================================================================
// Fused uint8 RGB + zero-pad + conv4x4_down(3 -> 96) -> FP16 [Hp/2, Wp/2, 96]
// P0=w, P1=h, P2=stride_bytes, P3=Wp, P4=Hp, P5=pad_l, P6=pad_t
// Dispatch: ((Wp/2 + 3)/4, Hp/2, 1), threads=(192,1,1): 4 pixels x 48 ch-pairs = 192 (0 idle threads, float4 weight loads!)
groupshared float gs_rgb[4][10][3];

[numthreads(192, 1, 1)]
void cs_conv4x4_down_u8_f16(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID) {
    uint Ho = P4 >> 1, Wo = P3 >> 1;
    uint yo = gid.y, xoBase = gid.x * 4u;
    if (yo >= Ho) return;
    uint t = tid3.x;

    if (t < 120u) {
        uint c = t % 3u, rem = t / 3u;
        uint lx = rem % 10u, ly = rem / 10u;
        int iy = int(yo * 2u) - 1 + int(ly);
        int ix = int(xoBase * 2u) - 1 + int(lx);
        float v = 0.0f;
        if (iy >= int(P6) && iy < int(P6 + P1) && ix >= int(P5) && ix < int(P5 + P0)) {
            uint bytePos = uint(iy - int(P6)) * P2 + uint(ix - int(P5)) * 3u + c;
            uint word = S0.Load(bytePos & ~3u);
            uint bval = (word >> ((bytePos & 3u) * 8u)) & 0xFFu;
            v = float(bval) * (1.0f / 255.0f);
        }
        gs_rgb[ly][lx][c] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    uint pair = t % 48u;
    uint px   = t / 48u;
    uint xo   = xoBase + px;
    if (xo < Wo) {
        uint c0 = pair * 2u, c1 = c0 + 1u;
        float a0 = asfloat(S2.Load(c0 * 4u));
        float a1 = asfloat(S2.Load(c1 * 4u));
        uint w0Base = c0 * 48u, w1Base = c1 * 48u;
        uint bx = px * 2u;
        [unroll] for (uint ky = 0u; ky < 4u; ++ky) {
            float4 v0 = float4(gs_rgb[ky][bx+0][0], gs_rgb[ky][bx+0][1], gs_rgb[ky][bx+0][2], gs_rgb[ky][bx+1][0]);
            float4 v1 = float4(gs_rgb[ky][bx+1][1], gs_rgb[ky][bx+1][2], gs_rgb[ky][bx+2][0], gs_rgb[ky][bx+2][1]);
            float4 v2 = float4(gs_rgb[ky][bx+2][2], gs_rgb[ky][bx+3][0], gs_rgb[ky][bx+3][1], gs_rgb[ky][bx+3][2]);
            uint rowOff = ky * 12u;
            a0 += dot(v0, asfloat(S1.Load4((w0Base + rowOff + 0u) * 4u)))
                + dot(v1, asfloat(S1.Load4((w0Base + rowOff + 4u) * 4u)))
                + dot(v2, asfloat(S1.Load4((w0Base + rowOff + 8u) * 4u)));
            a1 += dot(v0, asfloat(S1.Load4((w1Base + rowOff + 0u) * 4u)))
                + dot(v1, asfloat(S1.Load4((w1Base + rowOff + 4u) * 4u)))
                + dot(v2, asfloat(S1.Load4((w1Base + rowOff + 8u) * 4u)));
        }
        U0.Store(((yo * Wo + xo) * 48u + pair) * 4u, pack_h2(a0, a1));
    }
}

// Fused shared-memory tiled deconv4x4_up(96 FP16 -> 3) + crop + RGBA8/BGRA8 uint32 pack!
// ONLY 11.5 KB LDS -> high occupancy on Intel Iris Xe, AMD RDNA/Vega, and NVIDIA!
// P0=H, P1=W_in, P2=orig_w, P3=orig_h, P4=pad_l, P5=pad_t, P6=output_bgra
groupshared uint2 gs_dec[6][10][24];

[numthreads(128, 1, 1)]
void cs_deconv4x4_up_u8_f16(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID) {
    uint yo0 = gid.y * 8u, xo0 = gid.x * 16u;
    int iy0 = int(yo0 >> 1) - 1, ix0 = int(xo0 >> 1) - 1;
    uint t = tid3.x;

    for (uint idx = t; idx < 1440u; idx += 128u) {
        uint c4 = idx % 24u, rem = idx / 24u;
        uint lx = rem % 10u, ly = rem / 10u;
        int iy = iy0 + int(ly), ix = ix0 + int(lx);
        uint2 v = uint2(0u, 0u);
        if (iy >= 0 && iy < int(P0) && ix >= 0 && ix < int(P1)) {
            v = S0.Load2(((uint(iy) * P1 + uint(ix)) * 24u + c4) * 8u);
        }
        gs_dec[ly][lx][c4] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    uint yo = yo0 + (t >> 4), xo = xo0 + (t & 15u);
    if (yo < P5 || yo >= P5 + P3 || xo < P4 || xo >= P4 + P2) return;

    int ky0 = int((yo + 1u) & 1u), kx0 = int((xo + 1u) & 1u);
    float acc0 = asfloat(S2.Load(0u));
    float acc1 = asfloat(S2.Load(4u));
    float acc2 = asfloat(S2.Load(8u));

    [unroll] for (int ry = 0; ry < 2; ++ry) {
        int ky = ky0 + ry * 2;
        int sly = ((int(yo) + 1 - ky) >> 1) - iy0;
        [unroll] for (int rx = 0; rx < 2; ++rx) {
            int kx = kx0 + rx * 2;
            int slx = ((int(xo) + 1 - kx) >> 1) - ix0;
            uint w0Off = ((0u * 4u + uint(ky)) * 4u + uint(kx)) * 96u;
            uint w1Off = ((1u * 4u + uint(ky)) * 4u + uint(kx)) * 96u;
            uint w2Off = ((2u * 4u + uint(ky)) * 4u + uint(kx)) * 96u;
            for (uint c4 = 0u; c4 < 24u; ++c4) {
                float4 x4 = unpack_h4(gs_dec[sly][slx][c4]);
                float4 f0 = asfloat(S1.Load4((w0Off + c4 * 4u) * 4u));
                float4 f1 = asfloat(S1.Load4((w1Off + c4 * 4u) * 4u));
                float4 f2 = asfloat(S1.Load4((w2Off + c4 * 4u) * 4u));
                acc0 += dot(x4, f0);
                acc1 += dot(x4, f1);
                acc2 += dot(x4, f2);
            }
        }
    }
    uint r = uint(clamp((int)round(clamp(acc0, 0.0f, 1.0f) * 255.0f), 0, 255));
    uint g = uint(clamp((int)round(clamp(acc1, 0.0f, 1.0f) * 255.0f), 0, 255));
    uint b = uint(clamp((int)round(clamp(acc2, 0.0f, 1.0f) * 255.0f), 0, 255));
    uint pk = (P6 != 0u) ? (b | (g << 8) | (r << 16) | 0xFF000000u)
                         : (r | (g << 8) | (b << 16) | 0xFF000000u);
    U0.Store(((yo - P5) * P2 + (xo - P4)) * 4u, pk);
}

// ============================================================================
// 5. Vectorized float4 Bit-Exact Cross-Attention
//    P0=H, P1=W, P2=C, P3=win, P4=heads, P5=asuint(inv_sqrt_hd)
// ============================================================================
precise float det_rcpf(precise float x) {
    uint bits = asuint(x);
    uint E = bits >> 23;
    uint idx = (bits >> 19) & 15u;
    precise float y = INIT_RCP_TBL[idx] * asfloat((254u - E) << 23);
    precise float p0 = x * y; precise float d0 = 2.0f - p0; y = y * d0;
    precise float p1 = x * y; precise float d1 = 2.0f - p1; y = y * d1;
    precise float p2 = x * y; precise float d2 = 2.0f - p2; y = y * d2;
    return y;
}

precise float det_expf(precise float x) {
    if (x < -80.0f) return 0.0f;
    const float LOG2E  = 1.4426950408889634f;
    const float LN2_HI = 0.693145751953125f;
    const float LN2_LO = 1.4286067653301870e-6f;
    precise float fn = floor(x * LOG2E + 0.5f);
    int n = int(fn);
    precise float r = (x - fn * LN2_HI) - fn * LN2_LO;
    precise float p = 0.0083333338f;
    p = p * r + 0.041666668f;
    p = p * r + 0.16666667f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    return p * asfloat(uint(n + 127) << 23);
}

groupshared float4 gs_k4[64][5];
groupshared float4 gs_v4[64][5];

[numthreads(64, 1, 1)]
void cs_cross_attn(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID) {
    uint nTok = P3 * P3;
    uint i = tid3.x;
    uint w2 = P1 / P3;
    uint head = gid.x % P4;
    uint win  = gid.x / P4;
    uint wy = win / w2, wx = win % w2;
    uint c0 = head * 20u;

    uint pixByte = 0u;
    if (i < nTok) {
        uint py = i / P3, px = i % P3;
        pixByte = (((wy * P3 + py) * P1 + (wx * P3 + px)) * P2 + c0) * 4u;
        [unroll] for (uint d4 = 0u; d4 < 5u; ++d4) {
            gs_k4[i][d4] = asfloat(S1.Load4(pixByte + d4 * 16u));
            gs_v4[i][d4] = asfloat(S2.Load4(pixByte + d4 * 16u));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (i >= nTok) return;

    float4 qi[5];
    [unroll] for (uint d4 = 0u; d4 < 5u; ++d4) qi[d4] = asfloat(S0.Load4(pixByte + d4 * 16u));

    float scores[64];
    float max_s = -1e30f;
    float invSqrt = asfloat(P5);
    for (uint j = 0u; j < nTok; ++j) {
        precise float dacc = 0.0f;
        [unroll] for (uint d4 = 0u; d4 < 5u; ++d4) {
            float4 kj = gs_k4[j][d4];
            precise float p0 = qi[d4].x * kj.x; dacc = dacc + p0;
            precise float p1 = qi[d4].y * kj.y; dacc = dacc + p1;
            precise float p2 = qi[d4].z * kj.z; dacc = dacc + p2;
            precise float p3 = qi[d4].w * kj.w; dacc = dacc + p3;
        }
        precise float s = dacc * invSqrt;
        scores[j] = s;
        if (s > max_s) max_s = s;
    }

    precise float sum_e = 0.0f;
    for (uint j = 0u; j < nTok; ++j) {
        precise float e = det_expf(scores[j] - max_s);
        scores[j] = e;
        sum_e = sum_e + e;
    }
    precise float inv_sum = det_rcpf(sum_e);
    for (uint j = 0u; j < nTok; ++j) scores[j] = scores[j] * inv_sum;

    [unroll] for (uint d4 = 0u; d4 < 5u; ++d4) {
        precise float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint j = 0u; j < nTok; ++j) {
            precise float sj = scores[j];
            float4 vj = gs_v4[j][d4];
            precise float q0 = sj * vj.x; a0 = a0 + q0;
            precise float q1 = sj * vj.y; a1 = a1 + q1;
            precise float q2 = sj * vj.z; a2 = a2 + q2;
            precise float q3 = sj * vj.w; a3 = a3 + q3;
        }
        float4 pr = asfloat(S3.Load4(pixByte + d4 * 16u));
        precise float o0 = a0 + pr.x, o1 = a1 + pr.y, o2 = a2 + pr.z, o3 = a3 + pr.w;
        U0.Store4(pixByte + d4 * 16u, asuint(float4(o0, o1, o2, o3)));
    }
}

// ============================================================================
// 6. 100% GPU HPCM Scale Transitions & Compact 4-Wide Step Coding
// ============================================================================
// P0=Hy, P1=Wy
[numthreads(256, 1, 1)]
void cs_extract_s1_ctx(uint3 dtid : SV_DispatchThreadID) {
    uint H4 = P0 >> 2, W4 = P1 >> 2;
    uint total = H4 * W4 * 160u;
    uint idx = dtid.x;
    if (idx >= total) return;
    uint c4 = idx % 160u, pix = idx / 160u;
    uint y1 = pix / W4, x1 = pix % W4;
    uint is_mn = (c4 >= 80u) ? 1u : 0u;
    uint ch4 = c4 - is_mn * 80u;
    uint g = ch4 / 10u, q = g >> 1;
    uint sy = 2u * (2u * y1 + (q >> 1)) + uint(S2_DY_H[g]);
    uint sx = 2u * (2u * x1 + (q & 1u)) + uint(S2_DX_H[g]);
    U0.Store4((pix * 160u + c4) * 16u, S0.Load4(((sy * P1 + sx) * 160u + c4) * 16u));
}

[numthreads(256, 1, 1)]
void cs_extract_y_s1_s2(uint3 dtid : SV_DispatchThreadID) {
    uint H2 = P0 >> 1, W2 = P1 >> 1;
    uint total = H2 * W2 * 80u;
    uint idx = dtid.x;
    if (idx >= total) return;
    uint ch4 = idx % 80u, pix2 = idx / 80u;
    uint y2 = pix2 / W2, x2 = pix2 % W2;
    uint g = ch4 / 10u;
    uint sy = 2u * y2 + uint(S2_DY_H[g]);
    uint sx = 2u * x2 + uint(S2_DX_H[g]);
    uint4 v = S0.Load4(((sy * P1 + sx) * 80u + ch4) * 16u);
    U0.Store4((pix2 * 80u + ch4) * 16u, v);
    uint q = g >> 1;
    if ((y2 & 1u) == (q >> 1) && (x2 & 1u) == (q & 1u)) {
        uint W4 = W2 >> 1;
        U1.Store4((((y2 >> 1) * W4 + (x2 >> 1)) * 80u + ch4) * 16u, v);
    }
}

// S0=CtxNextS1, S1=YhatS1, S2=Common640 -> U0=CtxInS2, U1=YhatS2
[numthreads(256, 1, 1)]
void cs_trans_s1_to_s2(uint3 dtid : SV_DispatchThreadID) {
    uint H2 = P0 >> 1, W2 = P1 >> 1, W4 = W2 >> 1;
    uint total = H2 * W2 * 80u;
    uint idx = dtid.x;
    if (idx >= total) return;
    uint ch4 = idx % 80u, pix2 = idx / 80u;
    uint y2 = pix2 / W2, x2 = pix2 % W2;
    uint g = ch4 / 10u, q = g >> 1;
    uint skip_qy = q >> 1, skip_qx = q & 1u;

    uint4 sc_v, mn_v, yh_v;
    if ((y2 & 1u) == skip_qy && (x2 & 1u) == skip_qx) {
        uint p1 = (y2 >> 1) * W4 + (x2 >> 1);
        sc_v = S0.Load4((p1 * 160u + ch4) * 16u);
        mn_v = S0.Load4((p1 * 160u + 80u + ch4) * 16u);
        yh_v = S1.Load4((p1 * 80u + ch4) * 16u);
    } else {
        uint pair = y2 >> 1, halfW2 = W2 >> 1;
        uint rem = (skip_qy == 0u) ? (((y2 & 1u) == 0u) ? (x2 >> 1) : (halfW2 + x2))
                                   : (((y2 & 1u) == 0u) ? x2 : (W2 + (x2 >> 1)));
        uint src_skip_x = (g >= 4u) ? 1u : 0u;
        uint sy2 = (rem < halfW2) ? (2u * pair) : (2u * pair + 1u);
        uint sx2 = (rem < halfW2) ? (2u * rem + (1u - src_skip_x)) : (rem - halfW2);
        uint sp = (2u * sy2 + uint(S2_DY_H[g])) * P1 + (2u * sx2 + uint(S2_DX_H[g]));
        sc_v = S2.Load4((sp * 160u + ch4) * 16u);
        mn_v = S2.Load4((sp * 160u + 80u + ch4) * 16u);
        yh_v = uint4(0u, 0u, 0u, 0u);
    }
    U0.Store4((pix2 * 160u + ch4) * 16u, sc_v);
    U0.Store4((pix2 * 160u + 80u + ch4) * 16u, mn_v);
    U1.Store4((pix2 * 80u + ch4) * 16u, yh_v);
}

// S0=CtxNextS2, S1=YhatS2, S2=Common640 -> U0=CtxInS3, U1=YhatS3
[numthreads(256, 1, 1)]
void cs_trans_s2_to_s3(uint3 dtid : SV_DispatchThreadID) {
    uint W2 = P1 >> 1;
    uint total = P0 * P1 * 80u;
    uint idx = dtid.x;
    if (idx >= total) return;
    uint ch4 = idx % 80u, pix = idx / 80u;
    uint y = pix / P1, x = pix % P1;
    uint g = ch4 / 10u;

    uint4 sc_v, mn_v, yh_v;
    if (int(y & 1u) == S2_DY_H[g] && int(x & 1u) == S2_DX_H[g]) {
        uint p2 = (y >> 1) * W2 + (x >> 1);
        sc_v = S0.Load4((p2 * 160u + ch4) * 16u);
        mn_v = S0.Load4((p2 * 160u + 80u + ch4) * 16u);
        yh_v = S1.Load4((p2 * 80u + ch4) * 16u);
    } else {
        sc_v = S2.Load4((pix * 160u + ch4) * 16u);
        mn_v = S2.Load4((pix * 160u + 80u + ch4) * 16u);
        yh_v = uint4(0u, 0u, 0u, 0u);
    }
    U0.Store4((pix * 160u + ch4) * 16u, sc_v);
    U0.Store4((pix * 160u + 80u + ch4) * 16u, mn_v);
    U1.Store4((pix * 80u + ch4) * 16u, yh_v);
}

uint step_full_ch4(uint py, uint px, uint ch4, uint mode, uint step) {
    if (mode == 0u)      return (((py + px) & 1u) ^ step) * 40u + ch4;
    else if (mode == 1u) return ((((py & 1u) << 1) | (px & 1u)) ^ (3u - step)) * 20u + ch4;
    else                 return uint(INV_CAT_H[step + 2u][PAT_4X4_H[py & 3u][px & 3u]]) * 10u + ch4;
}

// 4-wide zero-stall encode step: S0=Ctx640, S1=Y_cur, S2=ScaleTbl -> U0=Yhat_cur, U1=OutYq(i16), U2=OutSidx(u8)
// P0=H, P1=W, P2=mode, P3=step, P4=out_elem_offset (multiple of 4!)
[numthreads(256, 1, 1)]
void cs_encode_step(uint3 dtid : SV_DispatchThreadID) {
    uint activeC4 = (P2 == 0u) ? 40u : ((P2 == 1u) ? 20u : 10u);
    uint total4 = P0 * P1 * activeC4;
    uint idx4 = dtid.x;
    if (idx4 >= total4) return;
    uint ch4 = idx4 % activeC4, pix = idx4 / activeC4;
    uint py = pix / P1, px = pix % P1;
    uint fc4 = step_full_ch4(py, px, ch4, P2, P3);

    float4 sc = asfloat(S0.Load4((pix * 160u + fc4) * 16u));
    float4 mn = asfloat(S0.Load4((pix * 160u + 80u + fc4) * 16u));
    float4 yv = asfloat(S1.Load4((pix * 80u + fc4) * 16u));

    precise float d0 = yv.x - mn.x, d1 = yv.y - mn.y, d2 = yv.z - mn.z, d3 = yv.w - mn.w;
    int q0 = (int)round(d0), q1 = (int)round(d1), q2 = (int)round(d2), q3 = (int)round(d3);
    precise float h0 = float(q0) + mn.x, h1 = float(q1) + mn.y, h2 = float(q2) + mn.z, h3 = float(q3) + mn.w;
    U0.Store4((pix * 80u + fc4) * 16u, asuint(float4(h0, h1, h2, h3)));

    uint yq01 = (uint(q0) & 0xFFFFu) | ((uint(q1) & 0xFFFFu) << 16);
    uint yq23 = (uint(q2) & 0xFFFFu) | ((uint(q3) & 0xFFFFu) << 16);
    uint si   = gpu_scale_lookup(sc.x, S2) | (gpu_scale_lookup(sc.y, S2) << 8) |
                (gpu_scale_lookup(sc.z, S2) << 16) | (gpu_scale_lookup(sc.w, S2) << 24);
    uint outIdx4 = (P4 >> 2) + idx4;
    U1.Store2(outIdx4 * 8u, uint2(yq01, yq23));
    U2.Store(outIdx4 * 4u, si);
}

// 4-wide decode step A: gather packed uint8 scale_idx ONLY! S0=Ctx640, S1=ScaleTbl -> U0=OutSidx
// P0=H, P1=W, P2=mode, P3=step
[numthreads(256, 1, 1)]
void cs_gather_step_sidx(uint3 dtid : SV_DispatchThreadID) {
    uint activeC4 = (P2 == 0u) ? 40u : ((P2 == 1u) ? 20u : 10u);
    uint total4 = P0 * P1 * activeC4;
    uint idx4 = dtid.x;
    if (idx4 >= total4) return;
    uint ch4 = idx4 % activeC4, pix = idx4 / activeC4;
    uint py = pix / P1, px = pix % P1;
    uint fc4 = step_full_ch4(py, px, ch4, P2, P3);
    float4 sc = asfloat(S0.Load4((pix * 160u + fc4) * 16u));
    uint si = gpu_scale_lookup(sc.x, S1) | (gpu_scale_lookup(sc.y, S1) << 8) |
              (gpu_scale_lookup(sc.z, S1) << 16) | (gpu_scale_lookup(sc.w, S1) << 24);
    U0.Store(idx4 * 4u, si);
}

// 4-wide decode step B: scatter int16 yq + add GPU-resident mn! S0=InYq(i16), S1=Ctx640 -> U0=Yhat_cur
// P0=H, P1=W, P2=mode, P3=step
[numthreads(256, 1, 1)]
void cs_scatter_yq_add_mn(uint3 dtid : SV_DispatchThreadID) {
    uint activeC4 = (P2 == 0u) ? 40u : ((P2 == 1u) ? 20u : 10u);
    uint total4 = P0 * P1 * activeC4;
    uint idx4 = dtid.x;
    if (idx4 >= total4) return;
    uint ch4 = idx4 % activeC4, pix = idx4 / activeC4;
    uint py = pix / P1, px = pix % P1;
    uint fc4 = step_full_ch4(py, px, ch4, P2, P3);

    uint2 raw = S0.Load2(idx4 * 8u);
    // Sign-extend 16-bit ints cleanly
    int q0 = int(raw.x << 16) >> 16;
    int q1 = int(raw.x) >> 16;
    int q2 = int(raw.y << 16) >> 16;
    int q3 = int(raw.y) >> 16;
    float4 mn = asfloat(S1.Load4((pix * 160u + 80u + fc4) * 16u));
    precise float h0 = float(q0) + mn.x, h1 = float(q1) + mn.y, h2 = float(q2) + mn.z, h3 = float(q3) + mn.w;
    U0.Store4((pix * 80u + fc4) * 16u, asuint(float4(h0, h1, h2, h3)));
}

// Fast buffer clear (zeroes uint4s without CPU staging!)
// P0=num_uint4
[numthreads(256, 1, 1)]
void cs_zero_u4(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x < P0) U0.Store4(dtid.x * 16u, uint4(0u, 0u, 0u, 0u));
}
