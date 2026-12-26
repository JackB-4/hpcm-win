// Zero-dependency Direct3D 12 HLSL SM 6.4 compute kernels for LIC-HPCM.
// Every arithmetic operation in the entropy subnetwork is designed to match
// native/core/hpcm_cpu.cpp 100% BIT-FOR-BIT for cross-device CPU <-> GPU compatibility!

// ============================================================================
// 1. Per-pixel dynamic asymmetric uint8 quantization (shifted to int8 [-128,127])
//    Outputs packed uint32 (4 int8s per uint32) + AScale[M] + ACenter[M]
// ============================================================================
cbuffer QuantParams : register(b0) {
    uint qM;
    uint qKin;
    uint qKpad4; // K_pad / 4
    uint qPad0;
};

StructuredBuffer<float>   QIn     : register(t0); // [M, K_in]
RWStructuredBuffer<uint>  QOut    : register(u0); // [M, K_pad / 4] packed int8 (q_u8 - 128)
RWStructuredBuffer<float> QScale  : register(u1); // [M]
RWStructuredBuffer<float> QCenter : register(u2); // [M]

groupshared float gs_min[256];
groupshared float gs_max[256];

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

[numthreads(256, 1, 1)]
void cs_quant_act(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint m = gid.x;
    if (m >= qM) return;
    uint t = tid.x;
    uint rowOff = m * qKin;

    float lmin = 3.402823466e+38f;
    float lmax = -3.402823466e+38f;
    for (uint k = t; k < qKin; k += 256) {
        float v = QIn[rowOff + k];
        lmin = min(lmin, v);
        lmax = max(lmax, v);
    }
    gs_min[t] = lmin;
    gs_max[t] = lmax;
    GroupMemoryBarrierWithGroupSync();

    [unroll] for (uint s = 128; s > 0; s >>= 1) {
        if (t < s) {
            gs_min[t] = min(gs_min[t], gs_min[t + s]);
            gs_max[t] = max(gs_max[t], gs_max[t + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    precise float xmin = gs_min[0];
    precise float xmax = gs_max[0];
    precise float rng = xmax - xmin;
    if (rng < 1e-8f) rng = 1e-8f;
    uint bits = asuint(rng);
    uint ceil_bits = (bits + 0x0007FFFFu) & 0xFFF80000u;
    uint E = ceil_bits >> 23;
    uint idx = (ceil_bits >> 19) & 15u;
    precise float sc = QUANT_SC_TBL[idx] * asfloat(E << 23);
    precise float inv_sc = QUANT_INV_TBL[idx] * asfloat((254u - E) << 23);

    if (t == 0) {
        QScale[m]  = sc;
        QCenter[m] = xmin + 128.0f * sc;
    }

    uint outOff = m * qKpad4;
    for (uint k4 = t; k4 < qKpad4; k4 += 256) {
        uint baseK = k4 * 4;
        uint packed = 0;
        [unroll] for (uint b = 0; b < 4; ++b) {
            uint k = baseK + b;
            int qi = 0; // 128 - 128 = 0 for padded tail
            if (k < qKin) {
                precise float diff = QIn[rowOff + k] - xmin;
                precise float scaled = diff * inv_sc;
                int qu = (int)round(scaled); // IEEE round-to-nearest-even (matches x86 cvtps_epi32!)
                qu = clamp(qu, 0, 255);
                qi = qu - 128;
            }
            packed |= (uint(qi) & 0xFFu) << (b * 8);
        }
        QOut[outOff + k4] = packed;
    }
}

// ============================================================================
// 2. High-throughput 128x128 tiled INT8xINT8 -> INT32 GEMM (SM 6.4 dot4add_i8packed)
//    Fused bit-exact dequantization + bias + optional LeakyReLU / Residual / AdaptMul
// ============================================================================
cbuffer GemmParams : register(b0) {
    uint gM;
    uint gN;
    uint gK4;        // K_pad / 4
    uint gFlags;     // bit0: LeakyReLU(0.01), bit1: +Residual, bit2: *AdaptParam
    uint gOutStride; // output row stride (0 -> gN)
    uint gOutOffset; // output column offset
    uint gPad0;
    uint gPad1;
};

StructuredBuffer<uint>  GA         : register(t0); // [M, K4] packed int8
StructuredBuffer<uint>  GB         : register(t1); // [N, K4] packed int8
StructuredBuffer<float> GAScale    : register(t2); // [M]
StructuredBuffer<float> GACenter   : register(t3); // [M]
StructuredBuffer<float> GBScale    : register(t4); // [N]
StructuredBuffer<float> GBSumS     : register(t5); // [N]
StructuredBuffer<float> GBias      : register(t6); // [N]
StructuredBuffer<float> GResAdapt  : register(t7); // residual [M, outStride] or adapt [N]
RWStructuredBuffer<float> GOut     : register(u0); // [M, outStride]

groupshared uint sA[128][17];
groupshared uint sB[128][17];

[numthreads(16, 16, 1)]
void cs_gemm_i8(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint rowBase = gid.y * 128;
    uint colBase = gid.x * 128;
    uint ty = tid.y;
    uint tx = tid.x;
    uint lin = ty * 16 + tx;

    int acc[8][8];
    [unroll] for (uint i = 0; i < 8; ++i)
        [unroll] for (uint j = 0; j < 8; ++j)
            acc[i][j] = 0;

    uint loadR0 = lin >> 4;
    uint loadK  = lin & 15;

    for (uint kb = 0; kb < gK4; kb += 16) {
        uint gk = kb + loadK;
        [unroll] for (uint s = 0; s < 8; ++s) {
            uint r = loadR0 + s * 16;
            uint gr = rowBase + r;
            uint gc = colBase + r;
            sA[r][loadK] = (gr < gM && gk < gK4) ? GA[gr * gK4 + gk] : 0;
            sB[r][loadK] = (gc < gN && gk < gK4) ? GB[gc * gK4 + gk] : 0;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint k = 0; k < 16; ++k) {
            uint a[8];
            uint b[8];
            [unroll] for (uint i = 0; i < 8; ++i) a[i] = sA[ty + i * 16][k];
            [unroll] for (uint j = 0; j < 8; ++j) b[j] = sB[tx + j * 16][k];

            [unroll] for (uint i = 0; i < 8; ++i)
                [unroll] for (uint j = 0; j < 8; ++j)
                    acc[i][j] = dot4add_i8packed(a[i], b[j], acc[i][j]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint stride = (gOutStride > 0) ? gOutStride : gN;
    float bSc[8], bSm[8], bi[8];
    [unroll] for (uint j = 0; j < 8; ++j) {
        uint gc = colBase + tx + j * 16;
        if (gc < gN) {
            bSc[j] = GBScale[gc];
            bSm[j] = GBSumS[gc];
            bi[j]  = GBias[gc];
        } else {
            bSc[j] = 0.0f; bSm[j] = 0.0f; bi[j] = 0.0f;
        }
    }

    [unroll] for (uint i = 0; i < 8; ++i) {
        uint gr = rowBase + ty + i * 16;
        if (gr < gM) {
            precise float aSc = GAScale[gr];
            precise float aMn = GACenter[gr];
            [unroll] for (uint j = 0; j < 8; ++j) {
                uint gc = colBase + tx + j * 16;
                if (gc < gN) {
                    // Exact non-contracted order matching hpcm_cpu.cpp apply_epilogue!
                    precise float t0 = float(acc[i][j]) * aSc;
                    precise float t1 = t0 * bSc[j];
                    precise float t2 = aMn * bSm[j];
                    precise float t3 = t1 + t2;
                    precise float v  = t3 + bi[j];
                    if ((gFlags & 1u) != 0 && v < 0.0f) v = v * 0.01f;
                    uint outIdx = gr * stride + gOutOffset + gc;
                    if ((gFlags & 2u) != 0) v = v + GResAdapt[outIdx];
                    if ((gFlags & 4u) != 0) v = v * GResAdapt[gc];
                    GOut[outIdx] = v;
                }
            }
        }
    }
}

// ============================================================================
// 3. Depthwise 3x3 convolution (fixed 9-tap order -> bit-exact with CPU!)
// ============================================================================
cbuffer DwParams : register(b0) {
    uint dH;
    uint dW;
    uint dC;
    uint dPad0;
};

StructuredBuffer<float>   DwIn   : register(t0); // [H, W, C]
StructuredBuffer<float>   DwW    : register(t1); // [9, C]
StructuredBuffer<float>   DwB    : register(t2); // [C]
RWStructuredBuffer<float> DwOut  : register(u0); // [H, W, C]

[numthreads(256, 1, 1)]
void cs_dwconv3x3(uint3 dtid : SV_DispatchThreadID) {
    uint total = dH * dW * dC;
    uint idx = dtid.x;
    if (idx >= total) return;
    uint c = idx % dC;
    uint pix = idx / dC;
    int y = int(pix / dW);
    int x = int(pix % dW);

    precise float acc = DwB[c];
    [unroll] for (int ky = -1; ky <= 1; ++ky) {
        int iy = y + ky;
        if (iy >= 0 && iy < int(dH)) {
            [unroll] for (int kx = -1; kx <= 1; ++kx) {
                int ix = x + kx;
                if (ix >= 0 && ix < int(dW)) {
                    uint kidx = uint((ky + 1) * 3 + (kx + 1));
                    precise float xv = DwIn[(uint(iy) * dW + uint(ix)) * dC + c];
                    precise float wv = DwW[kidx * dC + c];
                    precise float prod = xv * wv;
                    acc = acc + prod;
                }
            }
        }
    }
    DwOut[idx] = acc;
}

// ============================================================================
// 4. Layout helpers: im2col for pconv3x3, pack 2x2, unpack 2x2
// ============================================================================
cbuffer PackParams : register(b0) {
    uint pH;
    uint pW;
    uint pC;
    uint pN1;
    uint pY0;    // starting row for stripped im2col
    uint pRows;  // number of rows for stripped im2col
    uint pPad0;
    uint pPad1;
};

StructuredBuffer<float>   PIn    : register(t0);
RWStructuredBuffer<float> POut   : register(u0);
RWStructuredBuffer<float> PCopy  : register(u1); // optional copy for pconv

[numthreads(256, 1, 1)]
void cs_im2col_pconv(uint3 dtid : SV_DispatchThreadID) {
    uint rows = (pRows > 0) ? pRows : pH;
    uint total = rows * pW * 9 * pN1;
    uint idx = dtid.x;
    if (idx >= total) return;
    uint n1 = idx % pN1;
    uint rem = idx / pN1;
    uint kidx = rem % 9;
    uint pix = rem / 9;
    int y = int(pY0 + pix / pW);
    int x = int(pix % pW);
    int ky = int(kidx / 3) - 1;
    int kx = int(kidx % 3) - 1;
    int iy = y + ky;
    int ix = x + kx;
    float val = 0.0f;
    if (iy >= 0 && iy < int(pH) && ix >= 0 && ix < int(pW)) {
        val = PIn[(uint(iy) * pW + uint(ix)) * pC + n1];
    }
    POut[idx] = val;
}

[numthreads(256, 1, 1)]
void cs_pack_2x2(uint3 dtid : SV_DispatchThreadID) {
    uint Ho = pH / 2;
    uint Wo = pW / 2;
    uint total = Ho * Wo * 4 * pC;
    uint idx = dtid.x;
    if (idx >= total) return;
    uint c = idx % pC;
    uint rem = idx / pC;
    uint sub = rem & 3;
    uint pix = rem >> 2;
    uint yo = pix / Wo;
    uint xo = pix % Wo;
    uint dy = sub >> 1;
    uint dx = sub & 1;
    POut[idx] = PIn[((yo * 2 + dy) * pW + (xo * 2 + dx)) * pC + c];
}

[numthreads(256, 1, 1)]
void cs_unpack_2x2(uint3 dtid : SV_DispatchThreadID) {
    uint Wo = pW * 2;
    uint total = pH * pW * 4 * pC;
    uint idx = dtid.x;
    if (idx >= total) return;
    uint c = idx % pC;
    uint rem = idx / pC;
    uint sub = rem & 3;
    uint pix = rem >> 2;
    uint y = pix / pW;
    uint x = pix % pW;
    uint dy = sub >> 1;
    uint dx = sub & 1;
    POut[((y * 2 + dy) * Wo + (x * 2 + dx)) * pC + c] = PIn[idx];
}

// ============================================================================
// 5. conv4x4_down(3 -> 96) and deconv4x4_up(96 -> 3)
// ============================================================================
cbuffer C4Params : register(b0) {
    uint cH; // input H
    uint cW; // input W
    uint cPad0;
    uint cPad1;
};

StructuredBuffer<float>   C4In  : register(t0);
StructuredBuffer<float>   C4W   : register(t1);
StructuredBuffer<float>   C4B   : register(t2);
RWStructuredBuffer<float> C4Out : register(u0);

[numthreads(256, 1, 1)]
void cs_conv4x4_down(uint3 dtid : SV_DispatchThreadID) {
    uint Ho = cH / 2, Wo = cW / 2;
    uint total = Ho * Wo * 96;
    uint idx = dtid.x;
    if (idx >= total) return;
    uint co = idx % 96;
    uint pix = idx / 96;
    int yo = int(pix / Wo);
    int xo = int(pix % Wo);

    float acc = C4B[co];
    uint wBase = co * 48;
    [unroll] for (int ky = 0; ky < 4; ++ky) {
        int iy = yo * 2 - 1 + ky;
        if (iy >= 0 && iy < int(cH)) {
            [unroll] for (int kx = 0; kx < 4; ++kx) {
                int ix = xo * 2 - 1 + kx;
                if (ix >= 0 && ix < int(cW)) {
                    uint inBase = (uint(iy) * cW + uint(ix)) * 3;
                    uint kOff = wBase + uint((ky * 4 + kx) * 3);
                    acc += C4In[inBase + 0] * C4W[kOff + 0]
                         + C4In[inBase + 1] * C4W[kOff + 1]
                         + C4In[inBase + 2] * C4W[kOff + 2];
                }
            }
        }
    }
    C4Out[idx] = acc;
}

[numthreads(256, 1, 1)]
void cs_deconv4x4_up(uint3 dtid : SV_DispatchThreadID) {
    uint Ho = cH * 2, Wo = cW * 2;
    uint total = Ho * Wo * 3;
    uint idx = dtid.x;
    if (idx >= total) return;
    uint co = idx % 3;
    uint pix = idx / 3;
    int yo = int(pix / Wo);
    int xo = int(pix % Wo);

    int ky0 = (yo + 1) & 1;
    int kx0 = (xo + 1) & 1;
    float acc = C4B[co];

    for (int ky = ky0; ky < 4; ky += 2) {
        int iy = (yo + 1 - ky) >> 1;
        if (iy < 0 || iy >= int(cH)) continue;
        for (int kx = kx0; kx < 4; kx += 2) {
            int ix = (xo + 1 - kx) >> 1;
            if (ix < 0 || ix >= int(cW)) continue;
            uint inBase = (uint(iy) * cW + uint(ix)) * 96;
            uint wBase  = ((co * 4 + uint(ky)) * 4 + uint(kx)) * 96;
            for (uint c = 0; c < 96; ++c) {
                acc += C4In[inBase + c] * C4W[wBase + c];
            }
        }
    }
    C4Out[idx] = acc;
}

// ============================================================================
// 6. CrossAttentionCell windowed attention (bit-exact deterministic det_expf!)
//    Dispatch: (w1 * w2 * 32, 1, 1), 64 threads per group (1 thread per token i)
// ============================================================================
cbuffer AttnParams : register(b0) {
    uint aH;
    uint aW;
    uint aC;      // 640
    uint aWin;    // 4 or 8
    uint aHeads;  // 32
    uint aHeadDim;// 20
    float aInvSqrtHd;
    uint aPad0;
};

StructuredBuffer<float>   AQ   : register(t0);
StructuredBuffer<float>   AK   : register(t1);
StructuredBuffer<float>   AV   : register(t2);
StructuredBuffer<float>   APro : register(t3);
RWStructuredBuffer<float> AOut : register(u0);

static const float INIT_RCP_TBL[16] = {
    32.0f/33.0f, 32.0f/35.0f, 32.0f/37.0f, 32.0f/39.0f,
    32.0f/41.0f, 32.0f/43.0f, 32.0f/45.0f, 32.0f/47.0f,
    32.0f/49.0f, 32.0f/51.0f, 32.0f/53.0f, 32.0f/55.0f,
    32.0f/57.0f, 32.0f/59.0f, 32.0f/61.0f, 32.0f/63.0f
};

precise float det_rcpf(precise float x) {
    uint bits = asuint(x);
    uint E = bits >> 23;
    uint idx = (bits >> 19) & 15u;
    precise float y = INIT_RCP_TBL[idx] * asfloat((254u - E) << 23);
    precise float p0 = x * y;
    precise float d0 = 2.0f - p0;
    y = y * d0;
    precise float p1 = x * y;
    precise float d1 = 2.0f - p1;
    y = y * d1;
    precise float p2 = x * y;
    precise float d2 = 2.0f - p2;
    y = y * d2;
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
    float s2n = asfloat(uint(n + 127) << 23);
    return p * s2n;
}

groupshared float gs_k[64][20];
groupshared float gs_v[64][20];

[numthreads(64, 1, 1)]
void cs_cross_attn(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint nTok = aWin * aWin; // 16 or 64
    uint i = tid.x;
    uint w2 = aW / aWin;
    uint head = gid.x % aHeads;
    uint win  = gid.x / aHeads;
    uint wy   = win / w2;
    uint wx   = win % w2;
    uint c0   = head * aHeadDim;

    uint pixOff = 0;
    if (i < nTok) {
        uint py = i / aWin;
        uint px = i % aWin;
        pixOff = ((wy * aWin + py) * aW + (wx * aWin + px)) * aC + c0;
        for (uint d = 0; d < 20; ++d) {
            gs_k[i][d] = AK[pixOff + d];
            gs_v[i][d] = AV[pixOff + d];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (i >= nTok) return;

    float qi[20];
    for (uint d = 0; d < 20; ++d) qi[d] = AQ[pixOff + d];

    float scores[64];
    float max_s = -1e30f;
    for (uint j = 0; j < nTok; ++j) {
        precise float dot = 0.0f;
        for (uint d = 0; d < 20; ++d) {
            precise float prod = qi[d] * gs_k[j][d];
            dot = dot + prod;
        }
        precise float s = dot * aInvSqrtHd;
        scores[j] = s;
        if (s > max_s) max_s = s;
    }

    precise float sum_e = 0.0f;
    for (uint j = 0; j < nTok; ++j) {
        precise float e = det_expf(scores[j] - max_s);
        scores[j] = e;
        sum_e = sum_e + e;
    }
    precise float inv_sum = det_rcpf(sum_e);
    for (uint j = 0; j < nTok; ++j) scores[j] = scores[j] * inv_sum;

    for (uint d = 0; d < 20; ++d) {
        precise float acc = 0.0f;
        for (uint j = 0; j < nTok; ++j) {
            precise float prod = scores[j] * gs_v[j][d];
            acc = acc + prod;
        }
        precise float outv = acc + APro[pixOff + d];
        AOut[pixOff + d] = outv;
    }
}

// ============================================================================
// 7. Utility elementwise / concat / mul / active-step gather & scatter
// ============================================================================
cbuffer UtilParams : register(b0) {
    uint uN;      // element count or pixel count
    uint uA;      // extra param A
    uint uB;      // extra param B
    uint uC;      // extra param C
};

StructuredBuffer<float>   UIn0 : register(t0);
StructuredBuffer<float>   UIn1 : register(t1);
RWStructuredBuffer<float> UOut : register(u0);

[numthreads(256, 1, 1)]
void cs_mul_channel(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= uN) return;
    precise float v = UIn0[idx] * UIn1[idx % uA];
    UOut[idx] = v;
}

[numthreads(256, 1, 1)]
void cs_concat_960(uint3 dtid : SV_DispatchThreadID) {
    // uN = M * 960; UIn0 = ctx640 [M, 640], UIn1 = yhat320 [M, 320]
    uint idx = dtid.x;
    if (idx >= uN) return;
    uint c = idx % 960;
    uint m = idx / 960;
    UOut[idx] = (c < 640) ? UIn0[m * 640 + c] : UIn1[m * 320 + (c - 640)];
}

[numthreads(256, 1, 1)]
void cs_copy_buf(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= uN) return;
    UOut[idx] = UIn0[idx];
}

// Pack active step's scales and means from ctx640[H, W, 640] into compact [H, W, activeC]
// uN = H * W * activeC, uA = W, uB = mode (0=s1, 1=s2, 2=s3), uC = step
RWStructuredBuffer<float> UOutSc : register(u0);
RWStructuredBuffer<float> UOutMn : register(u1);

static const int INV_CAT_HLSL[8][8] = {
    {0, 4, 1, 5, 2, 6, 3, 7},
    {4, 0, 5, 1, 6, 2, 7, 3},
    {3, 7, 0, 4, 1, 5, 2, 6},
    {7, 3, 4, 0, 5, 1, 6, 2},
    {2, 6, 3, 7, 0, 4, 1, 5},
    {6, 2, 7, 3, 4, 0, 5, 1},
    {1, 5, 2, 6, 3, 7, 0, 4},
    {5, 1, 6, 2, 7, 3, 4, 0}
};
static const int PAT_4X4_HLSL[4][4] = {
    {0, 4, 1, 5},
    {6, 2, 7, 3},
    {1, 5, 0, 4},
    {7, 3, 6, 2}
};

[numthreads(256, 1, 1)]
void cs_gather_step_sm(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= uN) return;
    uint activeC = (uB == 0) ? 160u : ((uB == 1) ? 80u : 40u);
    uint ch = idx % activeC;
    uint pix = idx / activeC;
    uint py = pix / uA;
    uint px = pix % uA;
    uint fullC = 0;
    if (uB == 0) {
        uint halfIdx = ((py + px) & 1u) ^ uC;
        fullC = halfIdx * 160u + ch;
    } else if (uB == 1) {
        uint pos = ((py & 1u) << 1) | (px & 1u);
        uint q = pos ^ (3u - uC);
        fullC = q * 80u + ch;
    } else {
        uint pat = uint(PAT_4X4_HLSL[py & 3u][px & 3u]);
        uint g = uint(INV_CAT_HLSL[uC + 2u][pat]);
        fullC = g * 40u + ch;
    }
    UOutSc[idx] = UIn0[pix * 640u + fullC];
    UOutMn[idx] = UIn0[pix * 640u + 320u + fullC];
}

// Scatter active step's decoded y_hat[H*W*activeC] into y_hat_full[H*W*320]
[numthreads(256, 1, 1)]
void cs_scatter_step_yhat(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= uN) return;
    uint activeC = (uB == 0) ? 160u : ((uB == 1) ? 80u : 40u);
    uint ch = idx % activeC;
    uint pix = idx / activeC;
    uint py = pix / uA;
    uint px = pix % uA;
    uint fullC = 0;
    if (uB == 0) {
        uint halfIdx = ((py + px) & 1u) ^ uC;
        fullC = halfIdx * 160u + ch;
    } else if (uB == 1) {
        uint pos = ((py & 1u) << 1) | (px & 1u);
        uint q = pos ^ (3u - uC);
        fullC = q * 80u + ch;
    } else {
        uint pat = uint(PAT_4X4_HLSL[py & 3u][px & 3u]);
        uint g = uint(INV_CAT_HLSL[uC + 2u][pat]);
        fullC = g * 40u + ch;
    }
    UOut[pix * 320u + fullC] = UIn0[idx];
}
