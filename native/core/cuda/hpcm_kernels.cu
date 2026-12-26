// Zero-dependency CUDA C++ kernels for LIC-HPCM (compiled at build time via NVRTC to embedded PTX).
// Compiled twice:
//   - HPCM_SM80=1 (--gpu-architecture=compute_80 --fmad=false): INT8 Tensor Core mma.m16n8k32 + ldmatrix + cp.async
//   - HPCM_SM80=0 (--gpu-architecture=compute_61 --fmad=false): Universal NVIDIA DP4a fallback (GTX 10xx / 16xx / RTX 20xx)
//
// EVERY arithmetic operation in the entropy subnetwork matches hpcm_cpu.cpp & hpcm_kernels.hlsl 100% BIT-FOR-BIT!

extern "C" {

// ============================================================================
// Deterministic Bit-Exact Helpers (zero-division quant, exp, rcp, scale lookup)
// ============================================================================
__device__ __constant__ float QUANT_SC_TBL[16] = {
    16.0f / (16.0f * 255.0f), 17.0f / (16.0f * 255.0f), 18.0f / (16.0f * 255.0f), 19.0f / (16.0f * 255.0f),
    20.0f / (16.0f * 255.0f), 21.0f / (16.0f * 255.0f), 22.0f / (16.0f * 255.0f), 23.0f / (16.0f * 255.0f),
    24.0f / (16.0f * 255.0f), 25.0f / (16.0f * 255.0f), 26.0f / (16.0f * 255.0f), 27.0f / (16.0f * 255.0f),
    28.0f / (16.0f * 255.0f), 29.0f / (16.0f * 255.0f), 30.0f / (16.0f * 255.0f), 31.0f / (16.0f * 255.0f)
};
__device__ __constant__ float QUANT_INV_TBL[16] = {
    (16.0f * 255.0f) / 16.0f, (16.0f * 255.0f) / 17.0f, (16.0f * 255.0f) / 18.0f, (16.0f * 255.0f) / 19.0f,
    (16.0f * 255.0f) / 20.0f, (16.0f * 255.0f) / 21.0f, (16.0f * 255.0f) / 22.0f, (16.0f * 255.0f) / 23.0f,
    (16.0f * 255.0f) / 24.0f, (16.0f * 255.0f) / 25.0f, (16.0f * 255.0f) / 26.0f, (16.0f * 255.0f) / 27.0f,
    (16.0f * 255.0f) / 28.0f, (16.0f * 255.0f) / 29.0f, (16.0f * 255.0f) / 30.0f, (16.0f * 255.0f) / 31.0f
};
__device__ __constant__ float INIT_RCP_TBL[16] = {
    32.0f / 33.0f, 32.0f / 35.0f, 32.0f / 37.0f, 32.0f / 39.0f,
    32.0f / 41.0f, 32.0f / 43.0f, 32.0f / 45.0f, 32.0f / 47.0f,
    32.0f / 49.0f, 32.0f / 51.0f, 32.0f / 53.0f, 32.0f / 55.0f,
    32.0f / 57.0f, 32.0f / 59.0f, 32.0f / 61.0f, 32.0f / 63.0f
};
__device__ __constant__ int S2_DY_C[8] = {0, 1, 0, 1, 0, 1, 0, 1};
__device__ __constant__ int S2_DX_C[8] = {0, 1, 1, 0, 0, 1, 1, 0};
__device__ __constant__ int PAT_4X4_C[4][4] = {
    {0, 4, 1, 5}, {6, 2, 7, 3}, {1, 5, 0, 4}, {7, 3, 6, 2}
};
__device__ __constant__ int INV_CAT_C[8][8] = {
    {0, 4, 1, 5, 2, 6, 3, 7}, {4, 0, 5, 1, 6, 2, 7, 3},
    {3, 7, 0, 4, 1, 5, 2, 6}, {7, 3, 4, 0, 5, 1, 6, 2},
    {2, 6, 3, 7, 0, 4, 1, 5}, {6, 2, 7, 3, 4, 0, 5, 1},
    {1, 5, 2, 6, 3, 7, 0, 4}, {5, 1, 6, 2, 7, 3, 4, 0}
};

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ unsigned int f32x2_to_h2(float a, float b) {
    unsigned short ha = f32_to_f16(a), hb = f32_to_f16(b);
    return ((unsigned int)ha) | (((unsigned int)hb) << 16);
}
__device__ __forceinline__ float4 load_h4_as_f4(const unsigned short* p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    return make_float4(
        f16_to_f32((unsigned short)(raw.x & 0xFFFFu)),
        f16_to_f32((unsigned short)(raw.x >> 16)),
        f16_to_f32((unsigned short)(raw.y & 0xFFFFu)),
        f16_to_f32((unsigned short)(raw.y >> 16)));
}

__device__ __forceinline__ void det_quant_scales(float xmin, float xmax, float& sc, float& inv_sc, float& center) {
    float rng = __fsub_rn(xmax, xmin);
    if (rng < 1e-8f) rng = 1e-8f;
    unsigned int bits = __float_as_uint(rng);
    unsigned int ceil_bits = (bits + 0x0007FFFFu) & 0xFFF80000u;
    unsigned int E = ceil_bits >> 23;
    unsigned int idx = (ceil_bits >> 19) & 15u;
    sc     = __fmul_rn(QUANT_SC_TBL[idx],  __uint_as_float(E << 23));
    inv_sc = __fmul_rn(QUANT_INV_TBL[idx], __uint_as_float((254u - E) << 23));
    center = __fadd_rn(xmin, __fmul_rn(128.0f, sc));
}

__device__ __forceinline__ signed char quant_elem_i8(float v, float xmin, float inv_sc) {
    float diff = __fsub_rn(v, xmin);
    float scaled = __fmul_rn(diff, inv_sc);
    int qu = __float2int_rn(scaled); // IEEE round-to-nearest-even!
    if (qu < 0) qu = 0;
    else if (qu > 255) qu = 255;
    return (signed char)(qu - 128);
}

__device__ __forceinline__ float det_rcpf(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int E = bits >> 23;
    unsigned int idx = (bits >> 19) & 15u;
    float y = __fmul_rn(INIT_RCP_TBL[idx], __uint_as_float((254u - E) << 23));
    y = __fmul_rn(y, __fsub_rn(2.0f, __fmul_rn(x, y)));
    y = __fmul_rn(y, __fsub_rn(2.0f, __fmul_rn(x, y)));
    y = __fmul_rn(y, __fsub_rn(2.0f, __fmul_rn(x, y)));
    return y;
}

__device__ __forceinline__ float det_expf(float x) {
    if (x < -80.0f) return 0.0f;
    const float LOG2E  = 1.4426950408889634f;
    const float LN2_HI = 0.693145751953125f;
    const float LN2_LO = 1.4286067653301870e-6f;
    float fn = floorf(__fadd_rn(__fmul_rn(x, LOG2E), 0.5f));
    int n = (int)fn;
    float r = __fsub_rn(__fsub_rn(x, __fmul_rn(fn, LN2_HI)), __fmul_rn(fn, LN2_LO));
    float p = 0.0083333338f;
    p = __fadd_rn(__fmul_rn(p, r), 0.041666668f);
    p = __fadd_rn(__fmul_rn(p, r), 0.16666667f);
    p = __fadd_rn(__fmul_rn(p, r), 0.5f);
    p = __fadd_rn(__fmul_rn(p, r), 1.0f);
    p = __fadd_rn(__fmul_rn(p, r), 1.0f);
    float s2n = __uint_as_float((unsigned int)(n + 127) << 23);
    return __fmul_rn(p, s2n);
}

__device__ __forceinline__ unsigned char gpu_scale_lookup(float s, const float* __restrict__ tbl) {
    if (s <= tbl[0]) return 0;
    if (s > tbl[58]) return 59;
    int lo = 0, hi = 59;
    #pragma unroll
    for (int it = 0; it < 6; ++it) {
        int mid = (lo + hi) >> 1;
        if (s > tbl[mid]) lo = mid + 1;
        else hi = mid;
    }
    return (unsigned char)lo;
}

__device__ __forceinline__ void warp_minmax(float& mn, float& mx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float omn = __shfl_xor_sync(0xFFFFFFFFu, mn, off);
        float omx = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        mn = fminf(mn, omn);
        mx = fmaxf(mx, omx);
    }
}

__device__ __forceinline__ void block_minmax_256(float& mn, float& mx, float* s_min, float* s_max) {
    warp_minmax(mn, mx);
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31;
    if (lane == 0) { s_min[warp] = mn; s_max[warp] = mx; }
    __syncthreads();
    if (warp == 0) {
        float vmn = (lane < 8) ? s_min[lane] : 3.402823466e+38f;
        float vmx = (lane < 8) ? s_max[lane] : -3.402823466e+38f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            vmn = fminf(vmn, __shfl_xor_sync(0xFFFFFFFFu, vmn, off));
            vmx = fmaxf(vmx, __shfl_xor_sync(0xFFFFFFFFu, vmx, off));
        }
        if (lane == 0) { s_min[0] = vmn; s_max[0] = vmx; }
    }
    __syncthreads();
    mn = s_min[0];
    mx = s_max[0];
}

// ============================================================================
// 1. GEMM Kernels (SM 8.0+ INT8 Tensor Cores OR SM 6.1+ Vectorized DP4a)
// ============================================================================
#if !defined(HPCM_ONLY_COMMON)
#if defined(HPCM_SM80)

__device__ __forceinline__ unsigned int smem_u32addr(const void* ptr) {
    unsigned int addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
                 : "=r"(addr) : "l"(ptr));
    return addr;
}
__device__ __forceinline__ void cp_async_cg_16_z(unsigned int smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void ldmatrix_x4(unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3, unsigned int smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}
__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 128x128x64 INT8 Tensor Core GEMM (3-stage cp.async, L2 swizzle, 107 TOPS on RTX 3070!)
__global__ void __launch_bounds__(256, 2)
gemm_i8_128x128(
    const signed char* __restrict__ A, const signed char* __restrict__ B,
    const float* __restrict__ AScale, const float* __restrict__ ACenter,
    const float* __restrict__ BScale, const float* __restrict__ BSumS,
    const float* __restrict__ Bias, const float* __restrict__ Res, const float* __restrict__ Adapt,
    float* __restrict__ Out,
    unsigned int M, unsigned int N, unsigned int K,
    unsigned int flags, unsigned int outStride, unsigned int outOffset)
{
    __shared__ __align__(16) unsigned char smem[3][2][128][64];

    unsigned int grid_m = gridDim.y, grid_n = gridDim.x;
    unsigned int linear = blockIdx.y * grid_n + blockIdx.x;
    unsigned int blocks_per_group = 8u * grid_n;
    unsigned int group_id = linear / blocks_per_group;
    unsigned int first_m = group_id * 8u;
    unsigned int group_sz_m = (first_m + 8u <= grid_m) ? 8u : (grid_m - first_m);
    unsigned int in_group = linear - group_id * blocks_per_group;
    unsigned int block_m = (first_m + (in_group % group_sz_m)) * 128u;
    unsigned int block_n = (in_group / group_sz_m) * 128u;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31;
    const unsigned int warp_m = warp >> 1, warp_n = warp & 1;

    int acc[2][8][4] = {};
    const unsigned int ld_r0 = tid >> 2, ld_c = tid & 3;
    const unsigned int swz_c0 = ld_c ^ (ld_r0 & 3);
    const unsigned int swz_c1 = ld_c ^ ((ld_r0 + 64) & 3);
    const unsigned int ga0 = block_m + ld_r0, ga1 = ga0 + 64;
    const unsigned int gb0 = block_n + ld_r0, gb1 = gb0 + 64;
    const signed char* A_p0 = A + (size_t)(ga0 < M ? ga0 : 0) * K + ld_c * 16;
    const signed char* A_p1 = A + (size_t)(ga1 < M ? ga1 : 0) * K + ld_c * 16;
    const signed char* B_p0 = B + (size_t)(gb0 < N ? gb0 : 0) * K + ld_c * 16;
    const signed char* B_p1 = B + (size_t)(gb1 < N ? gb1 : 0) * K + ld_c * 16;
    const int a0_ok = (ga0 < M) ? 16 : 0, a1_ok = (ga1 < M) ? 16 : 0;
    const int b0_ok = (gb0 < N) ? 16 : 0, b1_ok = (gb1 < N) ? 16 : 0;

    const unsigned int num_k_tiles = (K + 63) >> 6;
    auto issue = [&](unsigned int kt, int s) {
        int km = (kt * 64 + ld_c * 16 < K) ? 16 : 0;
        cp_async_cg_16_z(smem_u32addr(&smem[s][0][ld_r0][swz_c0 * 16]),      A_p0 + kt * 64, a0_ok & km);
        cp_async_cg_16_z(smem_u32addr(&smem[s][0][ld_r0 + 64][swz_c1 * 16]), A_p1 + kt * 64, a1_ok & km);
        cp_async_cg_16_z(smem_u32addr(&smem[s][1][ld_r0][swz_c0 * 16]),      B_p0 + kt * 64, b0_ok & km);
        cp_async_cg_16_z(smem_u32addr(&smem[s][1][ld_r0 + 64][swz_c1 * 16]), B_p1 + kt * 64, b1_ok & km);
        asm volatile("cp.async.commit_group;\n");
    };
    if (num_k_tiles > 0) issue(0, 0);
    if (num_k_tiles > 1) issue(1, 1);

    const unsigned int a_r0 = warp_m * 32 + (lane & 15), a_r1 = a_r0 + 16;
    const unsigned int a_coff = lane >> 4;
    const unsigned int b_roff = ((lane >> 4) << 3) | (lane & 7);
    const unsigned int b_coff = (lane >> 3) & 1;

    int rs = 0, ws = 2;
    for (unsigned int kt = 0; kt < num_k_tiles; ++kt) {
        if (kt + 1 < num_k_tiles) asm volatile("cp.async.wait_group 1;\n");
        else                      asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (kt + 2 < num_k_tiles) issue(kt + 2, ws);

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned int cb = kh * 2;
            unsigned int ra0[4], ra1[4];
            ldmatrix_x4(ra0[0], ra0[1], ra0[2], ra0[3], smem_u32addr(&smem[rs][0][a_r0][((cb + a_coff) ^ (a_r0 & 3)) * 16]));
            ldmatrix_x4(ra1[0], ra1[1], ra1[2], ra1[3], smem_u32addr(&smem[rs][0][a_r1][((cb + a_coff) ^ (a_r1 & 3)) * 16]));
            #pragma unroll
            for (int nj2 = 0; nj2 < 4; ++nj2) {
                unsigned int br = warp_n * 64 + nj2 * 16 + b_roff;
                unsigned int rb0, rb1, rb2, rb3;
                ldmatrix_x4(rb0, rb1, rb2, rb3, smem_u32addr(&smem[rs][1][br][((cb + b_coff) ^ (br & 3)) * 16]));
                mma_m16n8k32_s8(acc[0][nj2*2+0][0], acc[0][nj2*2+0][1], acc[0][nj2*2+0][2], acc[0][nj2*2+0][3], ra0[0], ra0[1], ra0[2], ra0[3], rb0, rb1);
                mma_m16n8k32_s8(acc[0][nj2*2+1][0], acc[0][nj2*2+1][1], acc[0][nj2*2+1][2], acc[0][nj2*2+1][3], ra0[0], ra0[1], ra0[2], ra0[3], rb2, rb3);
                mma_m16n8k32_s8(acc[1][nj2*2+0][0], acc[1][nj2*2+0][1], acc[1][nj2*2+0][2], acc[1][nj2*2+0][3], ra1[0], ra1[1], ra1[2], ra1[3], rb0, rb1);
                mma_m16n8k32_s8(acc[1][nj2*2+1][0], acc[1][nj2*2+1][1], acc[1][nj2*2+1][2], acc[1][nj2*2+1][3], ra1[0], ra1[1], ra1[2], ra1[3], rb2, rb3);
            }
        }
        rs = (rs == 2) ? 0 : rs + 1;
        ws = (ws == 2) ? 0 : ws + 1;
    }

    const unsigned int gid = lane >> 2, tig = lane & 3;
    const unsigned int stride = (outStride > 0) ? outStride : N;
    const bool aligned2 = ((stride & 1u) == 0u) && ((outOffset & 1u) == 0u);
    float aSc[4], aMn[4]; unsigned int gr[4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        gr[mi*2+0] = block_m + warp_m * 32 + mi * 16 + gid;
        gr[mi*2+1] = gr[mi*2+0] + 8;
        aSc[mi*2+0] = (gr[mi*2+0] < M) ? AScale[gr[mi*2+0]]  : 0.0f;
        aMn[mi*2+0] = (gr[mi*2+0] < M) ? ACenter[gr[mi*2+0]] : 0.0f;
        aSc[mi*2+1] = (gr[mi*2+1] < M) ? AScale[gr[mi*2+1]]  : 0.0f;
        aMn[mi*2+1] = (gr[mi*2+1] < M) ? ACenter[gr[mi*2+1]] : 0.0f;
    }
    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
        unsigned int gc0 = block_n + warp_n * 64 + nj * 8 + tig * 2;
        if (aligned2 && gc0 + 1 < N) {
            float2 bSc = *reinterpret_cast<const float2*>(BScale + gc0);
            float2 bSm = *reinterpret_cast<const float2*>(BSumS + gc0);
            float2 bi  = *reinterpret_cast<const float2*>(Bias + gc0);
            float2 adp = (flags & 4u) ? *reinterpret_cast<const float2*>(Adapt + gc0) : make_float2(1.0f, 1.0f);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int r2 = 0; r2 < 2; ++r2) {
                    unsigned int row = gr[mi*2+r2];
                    if (row < M) {
                        float as = aSc[mi*2+r2], am = aMn[mi*2+r2];
                        float v0 = __fadd_rn(__fadd_rn(__fmul_rn(__fmul_rn((float)acc[mi][nj][r2*2+0], as), bSc.x), __fmul_rn(am, bSm.x)), bi.x);
                        float v1 = __fadd_rn(__fadd_rn(__fmul_rn(__fmul_rn((float)acc[mi][nj][r2*2+1], as), bSc.y), __fmul_rn(am, bSm.y)), bi.y);
                        if (flags & 1u) { if (v0 < 0.0f) v0 = __fmul_rn(v0, 0.01f); if (v1 < 0.0f) v1 = __fmul_rn(v1, 0.01f); }
                        size_t oi = (size_t)row * stride + outOffset + gc0;
                        if (flags & 8u) {
                            unsigned short* out_h = reinterpret_cast<unsigned short*>(Out);
                            if (flags & 2u) {
                                unsigned int rh = *reinterpret_cast<const unsigned int*>(reinterpret_cast<const unsigned short*>(Res) + oi);
                                v0 = __fadd_rn(v0, f16_to_f32((unsigned short)(rh & 0xFFFFu)));
                                v1 = __fadd_rn(v1, f16_to_f32((unsigned short)(rh >> 16)));
                            }
                            if (flags & 4u) { v0 = __fmul_rn(v0, adp.x); v1 = __fmul_rn(v1, adp.y); }
                            *reinterpret_cast<unsigned int*>(out_h + oi) = f32x2_to_h2(v0, v1);
                        } else {
                            if (flags & 2u) { float2 rv = *reinterpret_cast<const float2*>(Res + oi); v0 = __fadd_rn(v0, rv.x); v1 = __fadd_rn(v1, rv.y); }
                            if (flags & 4u) { v0 = __fmul_rn(v0, adp.x); v1 = __fmul_rn(v1, adp.y); }
                            *reinterpret_cast<float2*>(Out + oi) = make_float2(v0, v1);
                        }
                    }
                }
            }
        } else {
            for (int c_sub = 0; c_sub < 2; ++c_sub) {
                unsigned int gc = gc0 + c_sub;
                if (gc < N) {
                    float bSc0 = BScale[gc], bSm0 = BSumS[gc], bi0 = Bias[gc];
                    float adp0 = (flags & 4u) ? Adapt[gc] : 1.0f;
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        #pragma unroll
                        for (int r2 = 0; r2 < 2; ++r2) {
                            unsigned int row = gr[mi*2+r2];
                            if (row < M) {
                                float v0 = __fadd_rn(__fadd_rn(__fmul_rn(__fmul_rn((float)acc[mi][nj][r2*2+c_sub], aSc[mi*2+r2]), bSc0), __fmul_rn(aMn[mi*2+r2], bSm0)), bi0);
                                if ((flags & 1u) && v0 < 0.0f) v0 = __fmul_rn(v0, 0.01f);
                                size_t oi = (size_t)row * stride + outOffset + gc;
                                if (flags & 2u) v0 = __fadd_rn(v0, Res[oi]);
                                if (flags & 4u) v0 = __fmul_rn(v0, adp0);
                                Out[oi] = v0;
                            }
                        }
                    }
                }
            }
        }
    }
}

// 64x64x64 INT8 Tensor Core GEMM (4 warps, 4 CTAs/SM — fastest for N<=768 or M<=512!)
__global__ void __launch_bounds__(128, 4)
gemm_i8_64x64(
    const signed char* __restrict__ A, const signed char* __restrict__ B,
    const float* __restrict__ AScale, const float* __restrict__ ACenter,
    const float* __restrict__ BScale, const float* __restrict__ BSumS,
    const float* __restrict__ Bias, const float* __restrict__ Res, const float* __restrict__ Adapt,
    float* __restrict__ Out,
    unsigned int M, unsigned int N, unsigned int K,
    unsigned int flags, unsigned int outStride, unsigned int outOffset)
{
    __shared__ __align__(16) unsigned char smem[3][2][64][64];
    const unsigned int block_m = blockIdx.y * 64u;
    const unsigned int block_n = blockIdx.x * 64u;
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5, lane = tid & 31;
    const unsigned int warp_m = warp >> 1, warp_n = warp & 1;

    int acc[2][4][4] = {};
    const unsigned int ld_r0 = tid >> 2, ld_c = tid & 3;
    const unsigned int swz_c0 = ld_c ^ (ld_r0 & 3);
    const unsigned int swz_c1 = ld_c ^ ((ld_r0 + 32) & 3);
    const unsigned int ga0 = block_m + ld_r0, ga1 = ga0 + 32;
    const unsigned int gb0 = block_n + ld_r0, gb1 = gb0 + 32;
    const signed char* A_p0 = A + (size_t)(ga0 < M ? ga0 : 0) * K + ld_c * 16;
    const signed char* A_p1 = A + (size_t)(ga1 < M ? ga1 : 0) * K + ld_c * 16;
    const signed char* B_p0 = B + (size_t)(gb0 < N ? gb0 : 0) * K + ld_c * 16;
    const signed char* B_p1 = B + (size_t)(gb1 < N ? gb1 : 0) * K + ld_c * 16;
    const int a0_ok = (ga0 < M) ? 16 : 0, a1_ok = (ga1 < M) ? 16 : 0;
    const int b0_ok = (gb0 < N) ? 16 : 0, b1_ok = (gb1 < N) ? 16 : 0;

    const unsigned int num_k_tiles = (K + 63) >> 6;
    auto issue = [&](unsigned int kt, int s) {
        int km = (kt * 64 + ld_c * 16 < K) ? 16 : 0;
        cp_async_cg_16_z(smem_u32addr(&smem[s][0][ld_r0][swz_c0 * 16]),      A_p0 + kt * 64, a0_ok & km);
        cp_async_cg_16_z(smem_u32addr(&smem[s][0][ld_r0 + 32][swz_c1 * 16]), A_p1 + kt * 64, a1_ok & km);
        cp_async_cg_16_z(smem_u32addr(&smem[s][1][ld_r0][swz_c0 * 16]),      B_p0 + kt * 64, b0_ok & km);
        cp_async_cg_16_z(smem_u32addr(&smem[s][1][ld_r0 + 32][swz_c1 * 16]), B_p1 + kt * 64, b1_ok & km);
        asm volatile("cp.async.commit_group;\n");
    };
    if (num_k_tiles > 0) issue(0, 0);
    if (num_k_tiles > 1) issue(1, 1);

    const unsigned int a_r0 = warp_m * 32 + (lane & 15), a_r1 = a_r0 + 16;
    const unsigned int a_coff = lane >> 4;
    const unsigned int b_roff = ((lane >> 4) << 3) | (lane & 7);
    const unsigned int b_coff = (lane >> 3) & 1;

    int rs = 0, ws = 2;
    for (unsigned int kt = 0; kt < num_k_tiles; ++kt) {
        if (kt + 1 < num_k_tiles) asm volatile("cp.async.wait_group 1;\n");
        else                      asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (kt + 2 < num_k_tiles) issue(kt + 2, ws);

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned int cb = kh * 2;
            unsigned int ra0[4], ra1[4];
            ldmatrix_x4(ra0[0], ra0[1], ra0[2], ra0[3], smem_u32addr(&smem[rs][0][a_r0][((cb + a_coff) ^ (a_r0 & 3)) * 16]));
            ldmatrix_x4(ra1[0], ra1[1], ra1[2], ra1[3], smem_u32addr(&smem[rs][0][a_r1][((cb + a_coff) ^ (a_r1 & 3)) * 16]));
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned int br = warp_n * 32 + nj2 * 16 + b_roff;
                unsigned int rb0, rb1, rb2, rb3;
                ldmatrix_x4(rb0, rb1, rb2, rb3, smem_u32addr(&smem[rs][1][br][((cb + b_coff) ^ (br & 3)) * 16]));
                mma_m16n8k32_s8(acc[0][nj2*2+0][0], acc[0][nj2*2+0][1], acc[0][nj2*2+0][2], acc[0][nj2*2+0][3], ra0[0], ra0[1], ra0[2], ra0[3], rb0, rb1);
                mma_m16n8k32_s8(acc[0][nj2*2+1][0], acc[0][nj2*2+1][1], acc[0][nj2*2+1][2], acc[0][nj2*2+1][3], ra0[0], ra0[1], ra0[2], ra0[3], rb2, rb3);
                mma_m16n8k32_s8(acc[1][nj2*2+0][0], acc[1][nj2*2+0][1], acc[1][nj2*2+0][2], acc[1][nj2*2+0][3], ra1[0], ra1[1], ra1[2], ra1[3], rb0, rb1);
                mma_m16n8k32_s8(acc[1][nj2*2+1][0], acc[1][nj2*2+1][1], acc[1][nj2*2+1][2], acc[1][nj2*2+1][3], ra1[0], ra1[1], ra1[2], ra1[3], rb2, rb3);
            }
        }
        rs = (rs == 2) ? 0 : rs + 1;
        ws = (ws == 2) ? 0 : ws + 1;
    }

    const unsigned int gid = lane >> 2, tig = lane & 3;
    const unsigned int stride = (outStride > 0) ? outStride : N;
    const bool aligned2 = ((stride & 1u) == 0u) && ((outOffset & 1u) == 0u);
    float aSc[4], aMn[4]; unsigned int gr[4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        gr[mi*2+0] = block_m + warp_m * 32 + mi * 16 + gid;
        gr[mi*2+1] = gr[mi*2+0] + 8;
        aSc[mi*2+0] = (gr[mi*2+0] < M) ? AScale[gr[mi*2+0]]  : 0.0f;
        aMn[mi*2+0] = (gr[mi*2+0] < M) ? ACenter[gr[mi*2+0]] : 0.0f;
        aSc[mi*2+1] = (gr[mi*2+1] < M) ? AScale[gr[mi*2+1]]  : 0.0f;
        aMn[mi*2+1] = (gr[mi*2+1] < M) ? ACenter[gr[mi*2+1]] : 0.0f;
    }
    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        unsigned int gc0 = block_n + warp_n * 32 + nj * 8 + tig * 2;
        if (aligned2 && gc0 + 1 < N) {
            float2 bSc = *reinterpret_cast<const float2*>(BScale + gc0);
            float2 bSm = *reinterpret_cast<const float2*>(BSumS + gc0);
            float2 bi  = *reinterpret_cast<const float2*>(Bias + gc0);
            float2 adp = (flags & 4u) ? *reinterpret_cast<const float2*>(Adapt + gc0) : make_float2(1.0f, 1.0f);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int r2 = 0; r2 < 2; ++r2) {
                    unsigned int row = gr[mi*2+r2];
                    if (row < M) {
                        float as = aSc[mi*2+r2], am = aMn[mi*2+r2];
                        float v0 = __fadd_rn(__fadd_rn(__fmul_rn(__fmul_rn((float)acc[mi][nj][r2*2+0], as), bSc.x), __fmul_rn(am, bSm.x)), bi.x);
                        float v1 = __fadd_rn(__fadd_rn(__fmul_rn(__fmul_rn((float)acc[mi][nj][r2*2+1], as), bSc.y), __fmul_rn(am, bSm.y)), bi.y);
                        if (flags & 1u) { if (v0 < 0.0f) v0 = __fmul_rn(v0, 0.01f); if (v1 < 0.0f) v1 = __fmul_rn(v1, 0.01f); }
                        size_t oi = (size_t)row * stride + outOffset + gc0;
                        if (flags & 8u) {
                            unsigned short* out_h = reinterpret_cast<unsigned short*>(Out);
                            if (flags & 2u) {
                                unsigned int rh = *reinterpret_cast<const unsigned int*>(reinterpret_cast<const unsigned short*>(Res) + oi);
                                v0 = __fadd_rn(v0, f16_to_f32((unsigned short)(rh & 0xFFFFu)));
                                v1 = __fadd_rn(v1, f16_to_f32((unsigned short)(rh >> 16)));
                            }
                            if (flags & 4u) { v0 = __fmul_rn(v0, adp.x); v1 = __fmul_rn(v1, adp.y); }
                            *reinterpret_cast<unsigned int*>(out_h + oi) = f32x2_to_h2(v0, v1);
                        } else {
                            if (flags & 2u) { float2 rv = *reinterpret_cast<const float2*>(Res + oi); v0 = __fadd_rn(v0, rv.x); v1 = __fadd_rn(v1, rv.y); }
                            if (flags & 4u) { v0 = __fmul_rn(v0, adp.x); v1 = __fmul_rn(v1, adp.y); }
                            *reinterpret_cast<float2*>(Out + oi) = make_float2(v0, v1);
                        }
                    }
                }
            }
        } else {
            for (int c_sub = 0; c_sub < 2; ++c_sub) {
                unsigned int gc = gc0 + c_sub;
                if (gc < N) {
                    float bSc0 = BScale[gc], bSm0 = BSumS[gc], bi0 = Bias[gc];
                    float adp0 = (flags & 4u) ? Adapt[gc] : 1.0f;
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        #pragma unroll
                        for (int r2 = 0; r2 < 2; ++r2) {
                            unsigned int row = gr[mi*2+r2];
                            if (row < M) {
                                float v0 = __fadd_rn(__fadd_rn(__fmul_rn(__fmul_rn((float)acc[mi][nj][r2*2+c_sub], aSc[mi*2+r2]), bSc0), __fmul_rn(aMn[mi*2+r2], bSm0)), bi0);
                                if ((flags & 1u) && v0 < 0.0f) v0 = __fmul_rn(v0, 0.01f);
                                size_t oi = (size_t)row * stride + outOffset + gc;
                                if (flags & 2u) v0 = __fadd_rn(v0, Res[oi]);
                                if (flags & 4u) v0 = __fmul_rn(v0, adp0);
                                Out[oi] = v0;
                            }
                        }
                    }
                }
            }
        }
    }
}

#else // SM 6.1+ Universal NVIDIA DP4a fallback (GTX 10xx / GTX 16xx / RTX 20xx)

__device__ __forceinline__ int dp4a_s8(unsigned int a, unsigned int b, int c) {
    int d;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__global__ void __launch_bounds__(256)
gemm_i8_128x128(
    const signed char* __restrict__ A, const signed char* __restrict__ B,
    const float* __restrict__ AScale, const float* __restrict__ ACenter,
    const float* __restrict__ BScale, const float* __restrict__ BSumS,
    const float* __restrict__ Bias, const float* __restrict__ Res, const float* __restrict__ Adapt,
    float* __restrict__ Out,
    unsigned int M, unsigned int N, unsigned int K,
    unsigned int flags, unsigned int outStride, unsigned int outOffset)
{
    __shared__ unsigned int sA[2][128][17];
    __shared__ unsigned int sB[2][128][17];

    unsigned int rowBase = blockIdx.y * 128u;
    unsigned int colBase = blockIdx.x * 128u;
    unsigned int tid = threadIdx.x;
    unsigned int ty = tid >> 4, tx = tid & 15;
    unsigned int K4 = K >> 2;
    const unsigned int* A4 = reinterpret_cast<const unsigned int*>(A);
    const unsigned int* B4 = reinterpret_cast<const unsigned int*>(B);

    int acc[8][8] = {};
    unsigned int ldR = tid >> 4, ldK = tid & 15;
    unsigned int numTiles = (K4 + 15) >> 4;

    auto load_tile = [&](unsigned int kt, int st) {
        unsigned int gk = kt * 16 + ldK;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            unsigned int r = ldR + s * 16;
            unsigned int gr = rowBase + r, gc = colBase + r;
            sA[st][r][ldK] = (gr < M && gk < K4) ? A4[(size_t)gr * K4 + gk] : 0u;
            sB[st][r][ldK] = (gc < N && gk < K4) ? B4[(size_t)gc * K4 + gk] : 0u;
        }
    };

    if (numTiles > 0) load_tile(0, 0);
    __syncthreads();
    for (unsigned int kt = 0; kt < numTiles; ++kt) {
        int st = kt & 1;
        if (kt + 1 < numTiles) load_tile(kt + 1, st ^ 1);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            unsigned int a[8], b[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = sA[st][ty + i * 16][k];
            #pragma unroll
            for (int j = 0; j < 8; ++j) b[j] = sB[st][tx + j * 16][k];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = dp4a_s8(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

    unsigned int stride = (outStride > 0) ? outStride : N;
    float bSc[8], bSm[8], bi[8], adp[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned int gc = colBase + tx + j * 16;
        if (gc < N) {
            bSc[j] = BScale[gc]; bSm[j] = BSumS[gc]; bi[j] = Bias[gc];
            adp[j] = (flags & 4u) ? Adapt[gc] : 1.0f;
        } else { bSc[j] = bSm[j] = bi[j] = 0.0f; adp[j] = 1.0f; }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned int gr = rowBase + ty + i * 16;
        if (gr < M) {
            float aSc = AScale[gr], aMn = ACenter[gr];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned int gc = colBase + tx + j * 16;
                if (gc < N) {
                    float v = __fadd_rn(__fadd_rn(__fmul_rn(__fmul_rn((float)acc[i][j], aSc), bSc[j]), __fmul_rn(aMn, bSm[j])), bi[j]);
                    if ((flags & 1u) && v < 0.0f) v = __fmul_rn(v, 0.01f);
                    size_t oi = (size_t)gr * stride + outOffset + gc;
                    if (flags & 8u) {
                        if (flags & 2u) v = __fadd_rn(v, f16_to_f32(reinterpret_cast<const unsigned short*>(Res)[oi]));
                        if (flags & 4u) v = __fmul_rn(v, adp[j]);
                        reinterpret_cast<unsigned short*>(Out)[oi] = f32_to_f16(v);
                    } else {
                        if (flags & 2u) v = __fadd_rn(v, Res[oi]);
                        if (flags & 4u) v = __fmul_rn(v, adp[j]);
                        Out[oi] = v;
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128)
gemm_i8_64x64(
    const signed char* __restrict__ A, const signed char* __restrict__ B,
    const float* __restrict__ AScale, const float* __restrict__ ACenter,
    const float* __restrict__ BScale, const float* __restrict__ BSumS,
    const float* __restrict__ Bias, const float* __restrict__ Res, const float* __restrict__ Adapt,
    float* __restrict__ Out,
    unsigned int M, unsigned int N, unsigned int K,
    unsigned int flags, unsigned int outStride, unsigned int outOffset)
{
    __shared__ unsigned int sA[64][17];
    __shared__ unsigned int sB[64][17];
    unsigned int rowBase = blockIdx.y * 64u, colBase = blockIdx.x * 64u;
    unsigned int tid = threadIdx.x;
    unsigned int ty = tid >> 4, tx = tid & 15; // 8 x 16
    unsigned int K4 = K >> 2;
    const unsigned int* A4 = reinterpret_cast<const unsigned int*>(A);
    const unsigned int* B4 = reinterpret_cast<const unsigned int*>(B);

    int acc[8][4] = {};
    unsigned int ldR = tid >> 4, ldK = tid & 15;
    for (unsigned int kb = 0; kb < K4; kb += 16) {
        unsigned int gk = kb + ldK;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            unsigned int r = ldR + s * 8;
            unsigned int gr = rowBase + r, gc = colBase + r;
            sA[r][ldK] = (gr < M && gk < K4) ? A4[(size_t)gr * K4 + gk] : 0u;
            sB[r][ldK] = (gc < N && gk < K4) ? B4[(size_t)gc * K4 + gk] : 0u;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            unsigned int a[8], b[4];
            #pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = sA[ty + i * 8][k];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sB[tx + j * 16][k];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = dp4a_s8(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    unsigned int stride = (outStride > 0) ? outStride : N;
    float bSc[4], bSm[4], bi[4], adp[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned int gc = colBase + tx + j * 16;
        if (gc < N) { bSc[j] = BScale[gc]; bSm[j] = BSumS[gc]; bi[j] = Bias[gc]; adp[j] = (flags & 4u) ? Adapt[gc] : 1.0f; }
        else { bSc[j] = bSm[j] = bi[j] = 0.0f; adp[j] = 1.0f; }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned int gr = rowBase + ty + i * 8;
        if (gr < M) {
            float aSc = AScale[gr], aMn = ACenter[gr];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned int gc = colBase + tx + j * 16;
                if (gc < N) {
                    float v = __fadd_rn(__fadd_rn(__fmul_rn(__fmul_rn((float)acc[i][j], aSc), bSc[j]), __fmul_rn(aMn, bSm[j])), bi[j]);
                    if ((flags & 1u) && v < 0.0f) v = __fmul_rn(v, 0.01f);
                    size_t oi = (size_t)gr * stride + outOffset + gc;
                    if (flags & 8u) {
                        if (flags & 2u) v = __fadd_rn(v, f16_to_f32(reinterpret_cast<const unsigned short*>(Res)[oi]));
                        if (flags & 4u) v = __fmul_rn(v, adp[j]);
                        reinterpret_cast<unsigned short*>(Out)[oi] = f32_to_f16(v);
                    } else {
                        if (flags & 2u) v = __fadd_rn(v, Res[oi]);
                        if (flags & 4u) v = __fmul_rn(v, adp[j]);
                        Out[oi] = v;
                    }
                }
            }
        }
    }
}
#endif
#endif // !HPCM_ONLY_COMMON

// ============================================================================
// 2. Single-Pass Register-Cached Per-Pixel Activation Quantization (2x less DRAM!)
// ============================================================================
#if !defined(HPCM_ONLY_GEMM)
// Warp-per-row (8 rows per 256-thread block, ZERO __syncthreads!, SINGLE global read for K_in <= 512!)
__global__ void __launch_bounds__(256)
k_quant_act_warp(
    const float* __restrict__ In,
    signed char* __restrict__ QOut,
    float* __restrict__ QScale,
    float* __restrict__ QCenter,
    unsigned int M, unsigned int K_in, unsigned int K_pad)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned int m = blockIdx.x * 8u + warp;
    if (m >= M) return;

    const float* row = In + (size_t)m * K_in;
    unsigned int K4 = K_in >> 2;
    unsigned int Kpad4 = K_pad >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    unsigned int* dst4 = reinterpret_cast<unsigned int*>(QOut + (size_t)m * K_pad);

    float mn = 3.402823466e+38f, mx = -3.402823466e+38f;

    if ((K_in & 3u) == 0u && K4 <= 128u) {
        float4 reg[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            unsigned int k = lane + r * 32u;
            if (k < K4) {
                float4 v = row4[k];
                reg[r] = v;
                mn = fminf(mn, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
                mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            }
        }
        warp_minmax(mn, mx);
        float sc, inv_sc, center;
        det_quant_scales(mn, mx, sc, inv_sc, center);
        if (lane == 0) { QScale[m] = sc; QCenter[m] = center; }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            unsigned int k = lane + r * 32u;
            if (k < Kpad4) {
                unsigned int packed = 0;
                if (k < K4) {
                    float4 v = reg[r];
                    packed = ((unsigned int)(unsigned char)quant_elem_i8(v.x, mn, inv_sc)) |
                             ((unsigned int)(unsigned char)quant_elem_i8(v.y, mn, inv_sc) << 8) |
                             ((unsigned int)(unsigned char)quant_elem_i8(v.z, mn, inv_sc) << 16) |
                             ((unsigned int)(unsigned char)quant_elem_i8(v.w, mn, inv_sc) << 24);
                }
                dst4[k] = packed;
            }
        }
        return;
    }

    for (unsigned int k = lane; k < K4; k += 32) {
        float4 v = row4[k];
        mn = fminf(mn, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (unsigned int k = K4 * 4 + lane; k < K_in; k += 32) {
        float v = row[k]; mn = fminf(mn, v); mx = fmaxf(mx, v);
    }
    warp_minmax(mn, mx);

    float sc, inv_sc, center;
    det_quant_scales(mn, mx, sc, inv_sc, center);
    if (lane == 0) { QScale[m] = sc; QCenter[m] = center; }

    for (unsigned int k = lane; k < Kpad4; k += 32) {
        unsigned int packed = 0;
        if (k < K4) {
            float4 v = row4[k];
            packed = ((unsigned int)(unsigned char)quant_elem_i8(v.x, mn, inv_sc)) |
                     ((unsigned int)(unsigned char)quant_elem_i8(v.y, mn, inv_sc) << 8) |
                     ((unsigned int)(unsigned char)quant_elem_i8(v.z, mn, inv_sc) << 16) |
                     ((unsigned int)(unsigned char)quant_elem_i8(v.w, mn, inv_sc) << 24);
        } else {
            #pragma unroll
            for (unsigned int b = 0; b < 4; ++b) {
                unsigned int ki = k * 4 + b;
                signed char qi = (ki < K_in) ? quant_elem_i8(row[ki], mn, inv_sc) : (signed char)0;
                packed |= ((unsigned int)(unsigned char)qi) << (b * 8);
            }
        }
        dst4[k] = packed;
    }
}

// Block-per-row (256 threads per row, SINGLE global read for K_in <= 2048 -> covers 640, 768, 960, 1920!)
__global__ void __launch_bounds__(256)
k_quant_act_block(
    const float* __restrict__ In,
    signed char* __restrict__ QOut,
    float* __restrict__ QScale,
    float* __restrict__ QCenter,
    unsigned int M, unsigned int K_in, unsigned int K_pad)
{
    __shared__ float s_min[8], s_max[8];
    unsigned int m = blockIdx.x;
    if (m >= M) return;
    unsigned int tid = threadIdx.x;

    const float* row = In + (size_t)m * K_in;
    unsigned int K4 = K_in >> 2;
    unsigned int Kpad4 = K_pad >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    unsigned int* dst4 = reinterpret_cast<unsigned int*>(QOut + (size_t)m * K_pad);

    float mn = 3.402823466e+38f, mx = -3.402823466e+38f;

    if ((K_in & 3u) == 0u && K4 <= 512u) {
        float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < K4) {
            r0 = row4[tid];
            mn = fminf(fminf(r0.x, r0.y), fminf(r0.z, r0.w));
            mx = fmaxf(fmaxf(r0.x, r0.y), fmaxf(r0.z, r0.w));
        }
        if (tid + 256u < K4) {
            r1 = row4[tid + 256u];
            mn = fminf(mn, fminf(fminf(r1.x, r1.y), fminf(r1.z, r1.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(r1.x, r1.y), fmaxf(r1.z, r1.w)));
        }
        block_minmax_256(mn, mx, s_min, s_max);

        float sc, inv_sc, center;
        det_quant_scales(mn, mx, sc, inv_sc, center);
        if (tid == 0) { QScale[m] = sc; QCenter[m] = center; }

        if (tid < Kpad4) {
            unsigned int packed = 0;
            if (tid < K4) {
                packed = ((unsigned int)(unsigned char)quant_elem_i8(r0.x, mn, inv_sc)) |
                         ((unsigned int)(unsigned char)quant_elem_i8(r0.y, mn, inv_sc) << 8) |
                         ((unsigned int)(unsigned char)quant_elem_i8(r0.z, mn, inv_sc) << 16) |
                         ((unsigned int)(unsigned char)quant_elem_i8(r0.w, mn, inv_sc) << 24);
            }
            dst4[tid] = packed;
        }
        if (tid + 256u < Kpad4) {
            unsigned int packed = 0;
            if (tid + 256u < K4) {
                packed = ((unsigned int)(unsigned char)quant_elem_i8(r1.x, mn, inv_sc)) |
                         ((unsigned int)(unsigned char)quant_elem_i8(r1.y, mn, inv_sc) << 8) |
                         ((unsigned int)(unsigned char)quant_elem_i8(r1.z, mn, inv_sc) << 16) |
                         ((unsigned int)(unsigned char)quant_elem_i8(r1.w, mn, inv_sc) << 24);
            }
            dst4[tid + 256u] = packed;
        }
        return;
    }

    for (unsigned int k = tid; k < K4; k += 256) {
        float4 v = row4[k];
        mn = fminf(mn, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (unsigned int k = K4 * 4 + tid; k < K_in; k += 256) {
        float v = row[k]; mn = fminf(mn, v); mx = fmaxf(mx, v);
    }
    block_minmax_256(mn, mx, s_min, s_max);

    float sc, inv_sc, center;
    det_quant_scales(mn, mx, sc, inv_sc, center);
    if (tid == 0) { QScale[m] = sc; QCenter[m] = center; }

    for (unsigned int k = tid; k < Kpad4; k += 256) {
        unsigned int packed = 0;
        if (k < K4) {
            float4 v = row4[k];
            packed = ((unsigned int)(unsigned char)quant_elem_i8(v.x, mn, inv_sc)) |
                     ((unsigned int)(unsigned char)quant_elem_i8(v.y, mn, inv_sc) << 8) |
                     ((unsigned int)(unsigned char)quant_elem_i8(v.z, mn, inv_sc) << 16) |
                     ((unsigned int)(unsigned char)quant_elem_i8(v.w, mn, inv_sc) << 24);
        } else {
            #pragma unroll
            for (unsigned int b = 0; b < 4; ++b) {
                unsigned int ki = k * 4 + b;
                signed char qi = (ki < K_in) ? quant_elem_i8(row[ki], mn, inv_sc) : (signed char)0;
                packed |= ((unsigned int)(unsigned char)qi) << (b * 8);
            }
        }
        dst4[k] = packed;
    }
}

// ============================================================================
// 3. FUSED Single-Pass Data-Movement + Quantization Kernels (ZERO intermediate float DRAM!)
// ============================================================================

// Fused SINGLE-PASS im2col(3x3, N1) + quant_act (holds patch in registers for N1<=96 -> 100% single pass!)
__global__ void __launch_bounds__(256)
k_im2col_quant_pconv_warp(
    const float* __restrict__ X,
    signed char* __restrict__ QOut,
    float* __restrict__ QScale,
    float* __restrict__ QCenter,
    unsigned int H, unsigned int W, unsigned int C, unsigned int N1,
    unsigned int K_pad, unsigned int y0, unsigned int rows)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned int m = blockIdx.x * 8u + warp;
    unsigned int M = rows * W;
    if (m >= M) return;

    int y = (int)(y0 + m / W);
    int x = (int)(m % W);
    unsigned int N1_4 = N1 >> 2;
    unsigned int total_f4 = 9u * N1_4;
    unsigned int Kpad4 = K_pad >> 2;
    unsigned int* dst4 = reinterpret_cast<unsigned int*>(QOut + (size_t)m * K_pad);

    float mn = 3.402823466e+38f, mx = -3.402823466e+38f;

    if (total_f4 <= 224u) {
        float4 reg[7];
        #pragma unroll
        for (int r = 0; r < 7; ++r) {
            unsigned int i = lane + r * 32u;
            if (i < total_f4) {
                unsigned int kidx = i / N1_4;
                unsigned int c4 = i - kidx * N1_4;
                int iy = y + (int)(kidx / 3u) - 1;
                int ix = x + (int)(kidx % 3u) - 1;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (iy >= 0 && iy < (int)H && ix >= 0 && ix < (int)W) {
                    v = *reinterpret_cast<const float4*>(X + ((size_t)iy * W + ix) * C + c4 * 4);
                }
                reg[r] = v;
                mn = fminf(mn, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
                mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            }
        }
        warp_minmax(mn, mx);
        float sc, inv_sc, center;
        det_quant_scales(mn, mx, sc, inv_sc, center);
        if (lane == 0) { QScale[m] = sc; QCenter[m] = center; }

        #pragma unroll
        for (int r = 0; r < 7; ++r) {
            unsigned int i = lane + r * 32u;
            if (i < Kpad4) {
                unsigned int packed = 0;
                if (i < total_f4) {
                    float4 v = reg[r];
                    packed = ((unsigned int)(unsigned char)quant_elem_i8(v.x, mn, inv_sc)) |
                             ((unsigned int)(unsigned char)quant_elem_i8(v.y, mn, inv_sc) << 8) |
                             ((unsigned int)(unsigned char)quant_elem_i8(v.z, mn, inv_sc) << 16) |
                             ((unsigned int)(unsigned char)quant_elem_i8(v.w, mn, inv_sc) << 24);
                }
                dst4[i] = packed;
            }
        }
        return;
    }

    for (unsigned int i = lane; i < total_f4; i += 32) {
        unsigned int kidx = i / N1_4;
        unsigned int c4 = i - kidx * N1_4;
        int iy = y + (int)(kidx / 3u) - 1;
        int ix = x + (int)(kidx % 3u) - 1;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (iy >= 0 && iy < (int)H && ix >= 0 && ix < (int)W) {
            v = *reinterpret_cast<const float4*>(X + ((size_t)iy * W + ix) * C + c4 * 4);
        }
        mn = fminf(mn, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    warp_minmax(mn, mx);

    float sc, inv_sc, center;
    det_quant_scales(mn, mx, sc, inv_sc, center);
    if (lane == 0) { QScale[m] = sc; QCenter[m] = center; }

    for (unsigned int i = lane; i < Kpad4; i += 32) {
        unsigned int packed = 0;
        if (i < total_f4) {
            unsigned int kidx = i / N1_4;
            unsigned int c4 = i - kidx * N1_4;
            int iy = y + (int)(kidx / 3u) - 1;
            int ix = x + (int)(kidx % 3u) - 1;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (iy >= 0 && iy < (int)H && ix >= 0 && ix < (int)W) {
                v = *reinterpret_cast<const float4*>(X + ((size_t)iy * W + ix) * C + c4 * 4);
            }
            packed = ((unsigned int)(unsigned char)quant_elem_i8(v.x, mn, inv_sc)) |
                     ((unsigned int)(unsigned char)quant_elem_i8(v.y, mn, inv_sc) << 8) |
                     ((unsigned int)(unsigned char)quant_elem_i8(v.z, mn, inv_sc) << 16) |
                     ((unsigned int)(unsigned char)quant_elem_i8(v.w, mn, inv_sc) << 24);
        }
        dst4[i] = packed;
    }
}

// Fused SINGLE-PASS merge [PconvOut[0..N1-1], X[N1..C-1]] + quant_act (<= 5 float4s/lane for all C<=640!)
__global__ void __launch_bounds__(256)
k_merge_quant_pconv_warp(
    const float* __restrict__ PconvOut,
    const float* __restrict__ X,
    signed char* __restrict__ QOut,
    float* __restrict__ QScale,
    float* __restrict__ QCenter,
    unsigned int M, unsigned int C, unsigned int N1)
{
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned int m = blockIdx.x * 8u + warp;
    if (m >= M) return;

    unsigned int C4 = C >> 2, N1_4 = N1 >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(PconvOut + (size_t)m * N1);
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)m * C);

    float4 reg[5];
    float mn = 3.402823466e+38f, mx = -3.402823466e+38f;
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        unsigned int k = lane + r * 32u;
        if (k < C4) {
            float4 v = (k < N1_4) ? p4[k] : x4[k];
            reg[r] = v;
            mn = fminf(mn, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    }
    warp_minmax(mn, mx);

    float sc, inv_sc, center;
    det_quant_scales(mn, mx, sc, inv_sc, center);
    if (lane == 0) { QScale[m] = sc; QCenter[m] = center; }

    unsigned int* dst4 = reinterpret_cast<unsigned int*>(QOut + (size_t)m * C);
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        unsigned int k = lane + r * 32u;
        if (k < C4) {
            float4 v = reg[r];
            dst4[k] = ((unsigned int)(unsigned char)quant_elem_i8(v.x, mn, inv_sc)) |
                      ((unsigned int)(unsigned char)quant_elem_i8(v.y, mn, inv_sc) << 8) |
                      ((unsigned int)(unsigned char)quant_elem_i8(v.z, mn, inv_sc) << 16) |
                      ((unsigned int)(unsigned char)quant_elem_i8(v.w, mn, inv_sc) << 24);
        }
    }
}

// Fused SINGLE-PASS pack_2x2 + quant_act for conv2x2_down (<= 2 float4s/thread for all C<=384!)
__global__ void __launch_bounds__(256)
k_pack2x2_quant(
    const float* __restrict__ In,
    signed char* __restrict__ QOut,
    float* __restrict__ QScale,
    float* __restrict__ QCenter,
    unsigned int H, unsigned int W, unsigned int C)
{
    __shared__ float s_min[8], s_max[8];
    unsigned int Ho = H >> 1, Wo = W >> 1;
    unsigned int m = blockIdx.x;
    if (m >= Ho * Wo) return;
    unsigned int yo = m / Wo, xo = m % Wo;
    unsigned int tid = threadIdx.x;
    unsigned int C4 = C >> 2;
    unsigned int K4 = 4u * C4;

    float4 reg[2];
    float mn = 3.402823466e+38f, mx = -3.402823466e+38f;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        unsigned int k = tid + r * 256u;
        if (k < K4) {
            unsigned int sub = k / C4;
            unsigned int c4  = k - sub * C4;
            unsigned int sy = yo * 2 + (sub >> 1);
            unsigned int sx = xo * 2 + (sub & 1);
            float4 v = *reinterpret_cast<const float4*>(In + ((size_t)sy * W + sx) * C + c4 * 4);
            reg[r] = v;
            mn = fminf(mn, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    }
    block_minmax_256(mn, mx, s_min, s_max);

    float sc, inv_sc, center;
    det_quant_scales(mn, mx, sc, inv_sc, center);
    if (tid == 0) { QScale[m] = sc; QCenter[m] = center; }

    unsigned int* dst4 = reinterpret_cast<unsigned int*>(QOut + (size_t)m * (4u * C));
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        unsigned int k = tid + r * 256u;
        if (k < K4) {
            float4 v = reg[r];
            dst4[k] = ((unsigned int)(unsigned char)quant_elem_i8(v.x, mn, inv_sc)) |
                      ((unsigned int)(unsigned char)quant_elem_i8(v.y, mn, inv_sc) << 8) |
                      ((unsigned int)(unsigned char)quant_elem_i8(v.z, mn, inv_sc) << 16) |
                      ((unsigned int)(unsigned char)quant_elem_i8(v.w, mn, inv_sc) << 24);
        }
    }
}

// Vectorized float4 unpack_2x2 for deconv2x2_up
__global__ void __launch_bounds__(256)
k_unpack2x2(const float* __restrict__ In, float* __restrict__ Out, unsigned int H, unsigned int W, unsigned int C) {
    unsigned int C4 = C >> 2;
    unsigned int total = H * W * 4u * C4;
    unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    unsigned int c4  = idx % C4;
    unsigned int rem = idx / C4;
    unsigned int sub = rem & 3u;
    unsigned int pix = rem >> 2;
    unsigned int y = pix / W, x = pix % W;
    unsigned int Wo = W * 2u;
    unsigned int dy = sub >> 1, dx = sub & 1u;
    const float4* in4 = reinterpret_cast<const float4*>(In);
    float4* out4 = reinterpret_cast<float4*>(Out);
    out4[((size_t)(y * 2u + dy) * Wo + (x * 2u + dx)) * C4 + c4] = in4[idx];
}

// Fused concat_960(ctx640, yhat320) + quant_act -> ZERO p960 float buffer!
__global__ void __launch_bounds__(256)
k_concat960_quant(
    const float* __restrict__ Ctx640,
    const float* __restrict__ Yhat320,
    signed char* __restrict__ QOut,
    float* __restrict__ QScale,
    float* __restrict__ QCenter,
    unsigned int M)
{
    __shared__ float s_min[8], s_max[8];
    unsigned int m = blockIdx.x;
    if (m >= M) return;
    unsigned int tid = threadIdx.x; // 240 active threads out of 256 (960 / 4 = 240)!

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float mn = 3.402823466e+38f, mx = -3.402823466e+38f;
    if (tid < 240u) {
        if (tid < 160u) v = reinterpret_cast<const float4*>(Ctx640  + (size_t)m * 640u)[tid];
        else            v = reinterpret_cast<const float4*>(Yhat320 + (size_t)m * 320u)[tid - 160u];
        mn = fminf(fminf(v.x, v.y), fminf(v.z, v.w));
        mx = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
    }
    block_minmax_256(mn, mx, s_min, s_max);

    float sc, inv_sc, center;
    det_quant_scales(mn, mx, sc, inv_sc, center);
    if (tid == 0) { QScale[m] = sc; QCenter[m] = center; }

    if (tid < 240u) {
        unsigned int packed =
            ((unsigned int)(unsigned char)quant_elem_i8(v.x, mn, inv_sc)) |
            ((unsigned int)(unsigned char)quant_elem_i8(v.y, mn, inv_sc) << 8) |
            ((unsigned int)(unsigned char)quant_elem_i8(v.z, mn, inv_sc) << 16) |
            ((unsigned int)(unsigned char)quant_elem_i8(v.w, mn, inv_sc) << 24);
        reinterpret_cast<unsigned int*>(QOut + (size_t)m * 960u)[tid] = packed;
    }
}

// FUSED 8-PIXEL HORIZONTAL SLIDING-WINDOW DWConv3x3(C=960) + quant_act!
// Each 256-thread block handles 8 consecutive pixels (y, x0..x0+7):
//   - 2.4x fewer X global reads (3x10 instead of 8x9!), 8x fewer DwW/DwB reads, ONE __syncthreads() for all 8 pixels!
//   - Exact 9-tap accumulation order with __fmul_rn/__fadd_rn -> 100% BIT-EXACT!
// Dispatch: grid = ((W + 7) / 8, H, 1), block = (256, 1, 1)
__global__ void __launch_bounds__(256)
k_dwconv3x3_quant_960(
    const float* __restrict__ X,
    const float* __restrict__ DwW, // [9, 960]
    const float* __restrict__ DwB, // [960]
    signed char* __restrict__ QOut,
    float* __restrict__ QScale,
    float* __restrict__ QCenter,
    unsigned int H, unsigned int W)
{
    __shared__ float s_min[8][8]; // [pix 0..7][warp 0..7]
    __shared__ float s_max[8][8];
    __shared__ float r_min[8];
    __shared__ float r_max[8];

    int y = (int)blockIdx.y;
    int x0 = (int)(blockIdx.x * 8u);
    if (y >= (int)H || x0 >= (int)W) return;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31;

    float4 acc[8];
    if (tid < 240u) {
        float4 b0 = reinterpret_cast<const float4*>(DwB)[tid];
        #pragma unroll
        for (int p = 0; p < 8; ++p) acc[p] = b0;

        #pragma unroll
        for (int ky = -1; ky <= 1; ++ky) {
            int iy = y + ky;
            if (iy >= 0 && iy < (int)H) {
                unsigned int row_base_k = (unsigned int)((ky + 1) * 3);
                float4 w_l = reinterpret_cast<const float4*>(DwW + (size_t)(row_base_k + 0u) * 960u)[tid];
                float4 w_m = reinterpret_cast<const float4*>(DwW + (size_t)(row_base_k + 1u) * 960u)[tid];
                float4 w_r = reinterpret_cast<const float4*>(DwW + (size_t)(row_base_k + 2u) * 960u)[tid];

                const float* rowX = X + (size_t)iy * W * 960u;
                auto ld_pix = [&](int ix) -> float4 {
                    if (ix >= 0 && ix < (int)W)
                        return reinterpret_cast<const float4*>(rowX + (size_t)ix * 960u)[tid];
                    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                };

                float4 p0 = ld_pix(x0 - 1);
                float4 p1 = ld_pix(x0 + 0);
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    float4 p2 = ld_pix(x0 + p + 1);
                    if (x0 + p - 1 >= 0 && x0 + p - 1 < (int)W) {
                        acc[p].x = __fadd_rn(acc[p].x, __fmul_rn(p0.x, w_l.x));
                        acc[p].y = __fadd_rn(acc[p].y, __fmul_rn(p0.y, w_l.y));
                        acc[p].z = __fadd_rn(acc[p].z, __fmul_rn(p0.z, w_l.z));
                        acc[p].w = __fadd_rn(acc[p].w, __fmul_rn(p0.w, w_l.w));
                    }
                    if (x0 + p < (int)W) {
                        acc[p].x = __fadd_rn(acc[p].x, __fmul_rn(p1.x, w_m.x));
                        acc[p].y = __fadd_rn(acc[p].y, __fmul_rn(p1.y, w_m.y));
                        acc[p].z = __fadd_rn(acc[p].z, __fmul_rn(p1.z, w_m.z));
                        acc[p].w = __fadd_rn(acc[p].w, __fmul_rn(p1.w, w_m.w));
                    }
                    if (x0 + p + 1 < (int)W) {
                        acc[p].x = __fadd_rn(acc[p].x, __fmul_rn(p2.x, w_r.x));
                        acc[p].y = __fadd_rn(acc[p].y, __fmul_rn(p2.y, w_r.y));
                        acc[p].z = __fadd_rn(acc[p].z, __fmul_rn(p2.z, w_r.z));
                        acc[p].w = __fadd_rn(acc[p].w, __fmul_rn(p2.w, w_r.w));
                    }
                    p0 = p1;
                    p1 = p2;
                }
            }
        }
    }

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        float mn = 3.402823466e+38f, mx = -3.402823466e+38f;
        if (tid < 240u) {
            mn = fminf(fminf(acc[p].x, acc[p].y), fminf(acc[p].z, acc[p].w));
            mx = fmaxf(fmaxf(acc[p].x, acc[p].y), fmaxf(acc[p].z, acc[p].w));
        }
        warp_minmax(mn, mx);
        if (lane == 0) { s_min[p][warp] = mn; s_max[p][warp] = mx; }
    }
    __syncthreads();

    {
        float vmn = (lane < 8u) ? s_min[warp][lane] : 3.402823466e+38f;
        float vmx = (lane < 8u) ? s_max[warp][lane] : -3.402823466e+38f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            vmn = fminf(vmn, __shfl_xor_sync(0xFFFFFFFFu, vmn, off));
            vmx = fmaxf(vmx, __shfl_xor_sync(0xFFFFFFFFu, vmx, off));
        }
        if (lane == 0) { r_min[warp] = vmn; r_max[warp] = vmx; }
    }
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int px = x0 + p;
        if (px < (int)W) {
            size_t m = (size_t)y * W + (size_t)px;
            float mn = r_min[p], mx = r_max[p];
            float sc, inv_sc, center;
            det_quant_scales(mn, mx, sc, inv_sc, center);
            if (tid == 0) { QScale[m] = sc; QCenter[m] = center; }
            if (tid < 240u) {
                unsigned int packed =
                    ((unsigned int)(unsigned char)quant_elem_i8(acc[p].x, mn, inv_sc)) |
                    ((unsigned int)(unsigned char)quant_elem_i8(acc[p].y, mn, inv_sc) << 8) |
                    ((unsigned int)(unsigned char)quant_elem_i8(acc[p].z, mn, inv_sc) << 16) |
                    ((unsigned int)(unsigned char)quant_elem_i8(acc[p].w, mn, inv_sc) << 24);
                reinterpret_cast<unsigned int*>(QOut + m * 960u)[tid] = packed;
            }
        }
    }
}

// ============================================================================
// 4. Windowed Cross-Attention (Vectorized float4 + Bit-Exact det_expf / det_rcpf)
// ============================================================================
__global__ void __launch_bounds__(64, 8)
k_cross_attn(
    const float* __restrict__ AQ,
    const float* __restrict__ AK,
    const float* __restrict__ AV,
    const float* __restrict__ APro,
    float* __restrict__ AOut,
    unsigned int aH, unsigned int aW, unsigned int aC,
    unsigned int aWin, unsigned int aHeads, float aInvSqrtHd)
{
    // Padded to 20 -> 5 float4s per token!
    __shared__ float4 gs_k[64][5];
    __shared__ float4 gs_v[64][5];

    unsigned int nTok = aWin * aWin; // 16 or 64
    unsigned int i = threadIdx.x;
    unsigned int w2 = aW / aWin;
    unsigned int head = blockIdx.x % aHeads;
    unsigned int win  = blockIdx.x / aHeads;
    unsigned int wy = win / w2, wx = win % w2;
    unsigned int c0 = head * 20u; // head_dim is always 20 (multiple of 4!)

    size_t pixOff = 0;
    if (i < nTok) {
        unsigned int py = i / aWin, px = i % aWin;
        pixOff = ((size_t)(wy * aWin + py) * aW + (wx * aWin + px)) * aC + c0;
        const float4* k4 = reinterpret_cast<const float4*>(AK + pixOff);
        const float4* v4 = reinterpret_cast<const float4*>(AV + pixOff);
        #pragma unroll
        for (int d4 = 0; d4 < 5; ++d4) {
            gs_k[i][d4] = k4[d4];
            gs_v[i][d4] = v4[d4];
        }
    }
    __syncthreads();
    if (i >= nTok) return;

    float4 qi[5];
    const float4* q4 = reinterpret_cast<const float4*>(AQ + pixOff);
    #pragma unroll
    for (int d4 = 0; d4 < 5; ++d4) qi[d4] = q4[d4];

    float scores[64];
    float max_s = -1e30f;
    for (unsigned int j = 0; j < nTok; ++j) {
        float dot = 0.0f;
        #pragma unroll
        for (int d4 = 0; d4 < 5; ++d4) {
            float4 kj = gs_k[j][d4];
            dot = __fadd_rn(dot, __fmul_rn(qi[d4].x, kj.x));
            dot = __fadd_rn(dot, __fmul_rn(qi[d4].y, kj.y));
            dot = __fadd_rn(dot, __fmul_rn(qi[d4].z, kj.z));
            dot = __fadd_rn(dot, __fmul_rn(qi[d4].w, kj.w));
        }
        float s = __fmul_rn(dot, aInvSqrtHd);
        scores[j] = s;
        if (s > max_s) max_s = s;
    }

    float sum_e = 0.0f;
    for (unsigned int j = 0; j < nTok; ++j) {
        float e = det_expf(__fsub_rn(scores[j], max_s));
        scores[j] = e;
        sum_e = __fadd_rn(sum_e, e);
    }
    float inv_sum = det_rcpf(sum_e);
    for (unsigned int j = 0; j < nTok; ++j) scores[j] = __fmul_rn(scores[j], inv_sum);

    const float4* pro4 = reinterpret_cast<const float4*>(APro + pixOff);
    float4* out4 = reinterpret_cast<float4*>(AOut + pixOff);
    #pragma unroll
    for (int d4 = 0; d4 < 5; ++d4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (unsigned int j = 0; j < nTok; ++j) {
            float sj = scores[j];
            float4 vj = gs_v[j][d4];
            a0 = __fadd_rn(a0, __fmul_rn(sj, vj.x));
            a1 = __fadd_rn(a1, __fmul_rn(sj, vj.y));
            a2 = __fadd_rn(a2, __fmul_rn(sj, vj.z));
            a3 = __fadd_rn(a3, __fmul_rn(sj, vj.w));
        }
        float4 pr = pro4[d4];
        out4[d4] = make_float4(__fadd_rn(a0, pr.x), __fadd_rn(a1, pr.y), __fadd_rn(a2, pr.z), __fadd_rn(a3, pr.w));
    }
}

// ============================================================================
// 6. 100% GPU HPCM Scale Transitions & Step Coding (ZERO Full-Tensor CPU Sync!)
// ============================================================================

// Extract s2[H2, W2, 320] and s1[H4, W4, 320] for Y (encode) and CtxS1[H4, W4, 640] from Common640
__global__ void __launch_bounds__(256)
k_extract_s1_ctx(
    const float* __restrict__ Common640, // [Hy, Wy, 640]
    float* __restrict__ CtxS1,           // [H4, W4, 640]
    unsigned int Hy, unsigned int Wy)
{
    unsigned int H4 = Hy >> 2, W4 = Wy >> 2;
    unsigned int total = H4 * W4 * 160u; // 640 / 4 = 160 float4s per pixel!
    unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    unsigned int c4 = idx % 160u;
    unsigned int pix = idx / 160u;
    unsigned int y1 = pix / W4, x1 = pix % W4;

    unsigned int is_mn = (c4 >= 80u) ? 1u : 0u;
    unsigned int ch4 = c4 - is_mn * 80u; // 0..79 (representing 320 channels)
    unsigned int g = ch4 / 10u;          // 0..7 (40 ch = 10 float4s per group!)
    unsigned int q = g >> 1;             // 0..3 (quarter in s2->s1)
    unsigned int sy2 = 2u * y1 + (q >> 1);
    unsigned int sx2 = 2u * x1 + (q & 1u);
    unsigned int sy = 2u * sy2 + (unsigned int)S2_DY_C[g];
    unsigned int sx = 2u * sx2 + (unsigned int)S2_DX_C[g];

    const float4* src4 = reinterpret_cast<const float4*>(Common640 + ((size_t)sy * Wy + sx) * 640u);
    float4* dst4 = reinterpret_cast<float4*>(CtxS1 + (size_t)pix * 640u);
    dst4[c4] = src4[c4];
}

__global__ void __launch_bounds__(256)
k_extract_y_s1_s2(
    const float* __restrict__ Y,     // [Hy, Wy, 320]
    float* __restrict__ Y_s2,        // [H2, W2, 320]
    float* __restrict__ Y_s1,        // [H4, W4, 320]
    unsigned int Hy, unsigned int Wy)
{
    unsigned int H2 = Hy >> 1, W2 = Wy >> 1;
    unsigned int total = H2 * W2 * 80u; // 320 / 4 = 80 float4s
    unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    unsigned int ch4 = idx % 80u;
    unsigned int pix2 = idx / 80u;
    unsigned int y2 = pix2 / W2, x2 = pix2 % W2;
    unsigned int g = ch4 / 10u;
    unsigned int sy = 2u * y2 + (unsigned int)S2_DY_C[g];
    unsigned int sx = 2u * x2 + (unsigned int)S2_DX_C[g];
    float4 v = reinterpret_cast<const float4*>(Y + ((size_t)sy * Wy + sx) * 320u)[ch4];
    reinterpret_cast<float4*>(Y_s2 + (size_t)pix2 * 320u)[ch4] = v;

    unsigned int q = g >> 1;
    if ((y2 & 1u) == (q >> 1) && (x2 & 1u) == (q & 1u)) {
        unsigned int y1 = y2 >> 1, x1 = x2 >> 1, W4 = W2 >> 1;
        reinterpret_cast<float4*>(Y_s1 + ((size_t)y1 * W4 + x1) * 320u)[ch4] = v;
    }
}

// 100% GPU s1 -> s2 transition: recon_s1_to_s2(YhatS1) -> YhatS2 AND recon_s1_to_s2(CtxNextS1) + get_s2_hyper(Common640) -> CtxInS2!
// Exact O(1) closed-form replica of base.py get_s2_hyper_with_mask!
__global__ void __launch_bounds__(256)
k_trans_s1_to_s2(
    const float* __restrict__ CtxNextS1, // [H4, W4, 640]
    const float* __restrict__ YhatS1,    // [H4, W4, 320]
    const float* __restrict__ Common640, // [Hy, Wy, 640]
    float* __restrict__ CtxInS2,         // [H2, W2, 640]
    float* __restrict__ YhatS2,          // [H2, W2, 320]
    unsigned int Hy, unsigned int Wy)
{
    unsigned int H2 = Hy >> 1, W2 = Wy >> 1;
    unsigned int W4 = W2 >> 1;
    unsigned int total = H2 * W2 * 80u; // 80 float4s (handles scales, means, AND yhat together!)
    unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;

    unsigned int ch4 = idx % 80u;
    unsigned int pix2 = idx / 80u;
    unsigned int y2 = pix2 / W2, x2 = pix2 % W2;
    unsigned int g = ch4 / 10u; // 0..7
    unsigned int q = g >> 1;    // 0..3
    unsigned int skip_qy = q >> 1;
    unsigned int skip_qx = q & 1u;

    float4 sc_v, mn_v, yh_v;
    if ((y2 & 1u) == skip_qy && (x2 & 1u) == skip_qx) {
        // From s1 (recon_s1_to_s2); get_s2_hyper is 0 here!
        size_t p1 = (size_t)(y2 >> 1) * W4 + (x2 >> 1);
        sc_v = reinterpret_cast<const float4*>(CtxNextS1 + p1 * 640u)[ch4];
        mn_v = reinterpret_cast<const float4*>(CtxNextS1 + p1 * 640u + 320u)[ch4];
        yh_v = reinterpret_cast<const float4*>(YhatS1    + p1 * 320u)[ch4];
    } else {
        // From Common640 via exact O(1) 1D raster stream rank; recon_s1_to_s2 is 0 here!
        unsigned int pair = y2 >> 1;
        unsigned int halfW2 = W2 >> 1;
        unsigned int rem;
        if (skip_qy == 0u) {
            rem = ((y2 & 1u) == 0u) ? (x2 >> 1) : (halfW2 + x2);
        } else {
            rem = ((y2 & 1u) == 0u) ? x2 : (W2 + (x2 >> 1));
        }
        unsigned int src_skip_x = (g >= 4u) ? 1u : 0u;
        unsigned int sy2, sx2;
        if (rem < halfW2) {
            sy2 = 2u * pair;
            sx2 = 2u * rem + (1u - src_skip_x);
        } else {
            sy2 = 2u * pair + 1u;
            sx2 = rem - halfW2;
        }
        unsigned int sy = 2u * sy2 + (unsigned int)S2_DY_C[g];
        unsigned int sx = 2u * sx2 + (unsigned int)S2_DX_C[g];
        size_t sp = (size_t)sy * Wy + sx;
        sc_v = reinterpret_cast<const float4*>(Common640 + sp * 640u)[ch4];
        mn_v = reinterpret_cast<const float4*>(Common640 + sp * 640u + 320u)[ch4];
        yh_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    reinterpret_cast<float4*>(CtxInS2 + (size_t)pix2 * 640u)[ch4]        = sc_v;
    reinterpret_cast<float4*>(CtxInS2 + (size_t)pix2 * 640u + 320u)[ch4] = mn_v;
    reinterpret_cast<float4*>(YhatS2  + (size_t)pix2 * 320u)[ch4]        = yh_v;
}

// 100% GPU s2 -> s3 transition: recon_s2_to_s3(YhatS2) -> YhatS3 AND recon_s2_to_s3(CtxNextS2) + get_s3_hyper(Common640) -> CtxInS3!
__global__ void __launch_bounds__(256)
k_trans_s2_to_s3(
    const float* __restrict__ CtxNextS2, // [H2, W2, 640]
    const float* __restrict__ YhatS2,    // [H2, W2, 320]
    const float* __restrict__ Common640, // [Hy, Wy, 640]
    float* __restrict__ CtxInS3,         // [Hy, Wy, 640]
    float* __restrict__ YhatS3,          // [Hy, Wy, 320]
    unsigned int Hy, unsigned int Wy)
{
    unsigned int W2 = Wy >> 1;
    unsigned int total = Hy * Wy * 80u;
    unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;

    unsigned int ch4 = idx % 80u;
    unsigned int pix = idx / 80u;
    unsigned int y = pix / Wy, x = pix % Wy;
    unsigned int g = ch4 / 10u;

    float4 sc_v, mn_v, yh_v;
    if ((int)(y & 1u) == S2_DY_C[g] && (int)(x & 1u) == S2_DX_C[g]) {
        size_t p2 = (size_t)(y >> 1) * W2 + (x >> 1);
        sc_v = reinterpret_cast<const float4*>(CtxNextS2 + p2 * 640u)[ch4];
        mn_v = reinterpret_cast<const float4*>(CtxNextS2 + p2 * 640u + 320u)[ch4];
        yh_v = reinterpret_cast<const float4*>(YhatS2    + p2 * 320u)[ch4];
    } else {
        sc_v = reinterpret_cast<const float4*>(Common640 + (size_t)pix * 640u)[ch4];
        mn_v = reinterpret_cast<const float4*>(Common640 + (size_t)pix * 640u + 320u)[ch4];
        yh_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    reinterpret_cast<float4*>(CtxInS3 + (size_t)pix * 640u)[ch4]        = sc_v;
    reinterpret_cast<float4*>(CtxInS3 + (size_t)pix * 640u + 320u)[ch4] = mn_v;
    reinterpret_cast<float4*>(YhatS3  + (size_t)pix * 320u)[ch4]        = yh_v;
}

__device__ __forceinline__ unsigned int step_full_ch(unsigned int py, unsigned int px, unsigned int ch, unsigned int mode, unsigned int step) {
    if (mode == 0u) {
        unsigned int halfIdx = ((py + px) & 1u) ^ step;
        return halfIdx * 160u + ch;
    } else if (mode == 1u) {
        unsigned int pos = ((py & 1u) << 1) | (px & 1u);
        unsigned int q = pos ^ (3u - step);
        return q * 80u + ch;
    } else {
        unsigned int pat = (unsigned int)PAT_4X4_C[py & 3u][px & 3u];
        unsigned int g = (unsigned int)INV_CAT_C[step + 2u][pat];
        return g * 40u + ch;
    }
}

// ZERO-STALL ENCODE STEP: quantizes y -> yq, updates yhat in-place on GPU, outputs compact (int16 yq, uint8 sidx)!
__global__ void __launch_bounds__(256)
k_encode_step(
    const float* __restrict__ Ctx640,
    const float* __restrict__ Y_cur,
    float* __restrict__ Yhat_cur,
    const float* __restrict__ ScaleTbl,
    short* __restrict__ OutYq,
    unsigned char* __restrict__ OutSidx,
    unsigned int H, unsigned int W, unsigned int mode, unsigned int step)
{
    unsigned int activeC = (mode == 0u) ? 160u : ((mode == 1u) ? 80u : 40u);
    unsigned int total = H * W * activeC;
    unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;

    unsigned int ch  = idx % activeC;
    unsigned int pix = idx / activeC;
    unsigned int py = pix / W, px = pix % W;
    unsigned int fullC = step_full_ch(py, px, ch, mode, step);

    float sc = Ctx640[(size_t)pix * 640u + fullC];
    float mn = Ctx640[(size_t)pix * 640u + 320u + fullC];
    float yv = Y_cur[(size_t)pix * 320u + fullC];

    int yq = __float2int_rn(__fsub_rn(yv, mn)); // Exact IEEE round-to-nearest-even!
    Yhat_cur[(size_t)pix * 320u + fullC] = __fadd_rn((float)yq, mn);
    OutYq[idx]   = (short)yq;
    OutSidx[idx] = gpu_scale_lookup(sc, ScaleTbl);
}

// DECODE STEP PART A: Gather 1-byte uint8 scale_idx ONLY (8x smaller PCIe transfer than float sc+mn!)
__global__ void __launch_bounds__(256)
k_gather_step_sidx(
    const float* __restrict__ Ctx640,
    const float* __restrict__ ScaleTbl,
    unsigned char* __restrict__ OutSidx,
    unsigned int H, unsigned int W, unsigned int mode, unsigned int step)
{
    unsigned int activeC = (mode == 0u) ? 160u : ((mode == 1u) ? 80u : 40u);
    unsigned int total = H * W * activeC;
    unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;

    unsigned int ch  = idx % activeC;
    unsigned int pix = idx / activeC;
    unsigned int py = pix / W, px = pix % W;
    unsigned int fullC = step_full_ch(py, px, ch, mode, step);

    float sc = Ctx640[(size_t)pix * 640u + fullC];
    OutSidx[idx] = gpu_scale_lookup(sc, ScaleTbl);
}

// DECODE STEP PART B: Scatter uploaded int16 yq + add GPU-resident mn -> Yhat_cur!
__global__ void __launch_bounds__(256)
k_scatter_yq_add_mn(
    const short* __restrict__ InYq,
    const float* __restrict__ Ctx640,
    float* __restrict__ Yhat_cur,
    unsigned int H, unsigned int W, unsigned int mode, unsigned int step)
{
    unsigned int activeC = (mode == 0u) ? 160u : ((mode == 1u) ? 80u : 40u);
    unsigned int total = H * W * activeC;
    unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;

    unsigned int ch  = idx % activeC;
    unsigned int pix = idx / activeC;
    unsigned int py = pix / W, px = pix % W;
    unsigned int fullC = step_full_ch(py, px, ch, mode, step);

    float mn = Ctx640[(size_t)pix * 640u + 320u + fullC];
    Yhat_cur[(size_t)pix * 320u + fullC] = __fadd_rn((float)InYq[idx], mn);
}

// ============================================================================
// 7. FP16-Activation Transform Kernels for g_a & g_s (2x LESS VRAM BANDWIDTH!)
//    Note: g_a & g_s never affect rANS determinism -> 100% bit-exact cross-device!
// ============================================================================
__global__ void __launch_bounds__(256)
k_conv4x4_down_u8_f16(
    const unsigned char* __restrict__ Rgb,
    const float* __restrict__ W, // [96, 48]
    const float* __restrict__ B, // [96]
    unsigned short* __restrict__ Out,
    unsigned int w, unsigned int h, unsigned int stride,
    unsigned int Wp, unsigned int Hp, unsigned int pad_l, unsigned int pad_t)
{
    __shared__ float sIn[4][18][3];
    unsigned int Ho = Hp >> 1, Wo = Wp >> 1;
    unsigned int yo = blockIdx.y;
    unsigned int xo_base = blockIdx.x * 8u;
    if (yo >= Ho) return;

    unsigned int tid = threadIdx.x;
    const float inv255 = 1.0f / 255.0f;
    if (tid < 216u) {
        unsigned int c = tid % 3u;
        unsigned int rem = tid / 3u;
        unsigned int lx = rem % 18u;
        unsigned int ly = rem / 18u;
        int iy = (int)(yo * 2u) - 1 + (int)ly;
        int ix = (int)(xo_base * 2u) - 1 + (int)lx;
        float v = 0.0f;
        if (iy >= (int)pad_t && iy < (int)(pad_t + h) && ix >= (int)pad_l && ix < (int)(pad_l + w)) {
            v = (float)Rgb[(size_t)(iy - (int)pad_t) * stride + (size_t)(ix - (int)pad_l) * 3u + c] * inv255;
        }
        sIn[ly][lx][c] = v;
    }
    __syncthreads();

    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int xo = xo_base + warp;
    if (xo >= Wo) return;

    float acc0 = B[lane], acc1 = B[lane + 32u], acc2 = B[lane + 64u];
    const float* w0 = W + (size_t)lane * 48u;
    const float* w1 = W + (size_t)(lane + 32u) * 48u;
    const float* w2 = W + (size_t)(lane + 64u) * 48u;
    #pragma unroll
    for (int ky = 0; ky < 4; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 4; ++kx) {
            unsigned int kOff = (unsigned int)((ky * 4 + kx) * 3);
            float p0 = sIn[ky][warp * 2u + kx][0];
            float p1 = sIn[ky][warp * 2u + kx][1];
            float p2 = sIn[ky][warp * 2u + kx][2];
            acc0 += p0 * w0[kOff] + p1 * w0[kOff + 1] + p2 * w0[kOff + 2];
            acc1 += p0 * w1[kOff] + p1 * w1[kOff + 1] + p2 * w1[kOff + 2];
            acc2 += p0 * w2[kOff] + p1 * w2[kOff + 1] + p2 * w2[kOff + 2];
        }
    }
    unsigned short* dst = Out + ((size_t)yo * Wo + xo) * 96u;
    dst[lane]       = f32_to_f16(acc0);
    dst[lane + 32u] = f32_to_f16(acc1);
    dst[lane + 64u] = f32_to_f16(acc2);
}

__global__ void __launch_bounds__(256)
k_quant_act_f16_warp(
    const unsigned short* __restrict__ In,
    signed char* __restrict__ QOut,
    float* __restrict__ QScale,
    float* __restrict__ QCenter,
    unsigned int M, unsigned int K_in, unsigned int K_pad)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned int m = blockIdx.x * 8u + warp;
    if (m >= M) return;
    const unsigned short* row = In + (size_t)m * K_in;
    unsigned int K4 = K_in >> 2, Kpad4 = K_pad >> 2;
    unsigned int* dst4 = reinterpret_cast<unsigned int*>(QOut + (size_t)m * K_pad);

    float4 reg[4];
    float mn = 3.402823466e+38f, mx = -3.402823466e+38f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        unsigned int k = lane + r * 32u;
        if (k < K4) {
            float4 v = load_h4_as_f4(row + k * 4u);
            reg[r] = v;
            mn = fminf(mn, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    }
    warp_minmax(mn, mx);
    float sc, inv_sc, center;
    det_quant_scales(mn, mx, sc, inv_sc, center);
    if (lane == 0) { QScale[m] = sc; QCenter[m] = center; }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        unsigned int k = lane + r * 32u;
        if (k < Kpad4) {
            unsigned int packed = 0;
            if (k < K4) {
                float4 v = reg[r];
                packed = ((unsigned int)(unsigned char)quant_elem_i8(v.x, mn, inv_sc)) |
                         ((unsigned int)(unsigned char)quant_elem_i8(v.y, mn, inv_sc) << 8) |
                         ((unsigned int)(unsigned char)quant_elem_i8(v.z, mn, inv_sc) << 16) |
                         ((unsigned int)(unsigned char)quant_elem_i8(v.w, mn, inv_sc) << 24);
            }
            dst4[k] = packed;
        }
    }
}

__global__ void __launch_bounds__(256)
k_quant_act_f16_block(
    const unsigned short* __restrict__ In,
    signed char* __restrict__ QOut,
    float* __restrict__ QScale,
    float* __restrict__ QCenter,
    unsigned int M, unsigned int K_in, unsigned int K_pad)
{
    __shared__ float s_min[8], s_max[8];
    unsigned int m = blockIdx.x;
    if (m >= M) return;
    unsigned int tid = threadIdx.x;
    const unsigned short* row = In + (size_t)m * K_in;
    unsigned int K4 = K_in >> 2, Kpad4 = K_pad >> 2;
    unsigned int* dst4 = reinterpret_cast<unsigned int*>(QOut + (size_t)m * K_pad);

    float4 r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float mn = 3.402823466e+38f, mx = -3.402823466e+38f;
    if (tid < K4) {
        r0 = load_h4_as_f4(row + tid * 4u);
        mn = fminf(fminf(r0.x, r0.y), fminf(r0.z, r0.w));
        mx = fmaxf(fmaxf(r0.x, r0.y), fmaxf(r0.z, r0.w));
    }
    if (tid + 256u < K4) {
        r1 = load_h4_as_f4(row + (tid + 256u) * 4u);
        mn = fminf(mn, fminf(fminf(r1.x, r1.y), fminf(r1.z, r1.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(r1.x, r1.y), fmaxf(r1.z, r1.w)));
    }
    block_minmax_256(mn, mx, s_min, s_max);
    float sc, inv_sc, center;
    det_quant_scales(mn, mx, sc, inv_sc, center);
    if (tid == 0) { QScale[m] = sc; QCenter[m] = center; }
    if (tid < Kpad4) {
        unsigned int packed = 0;
        if (tid < K4) {
            packed = ((unsigned int)(unsigned char)quant_elem_i8(r0.x, mn, inv_sc)) |
                     ((unsigned int)(unsigned char)quant_elem_i8(r0.y, mn, inv_sc) << 8) |
                     ((unsigned int)(unsigned char)quant_elem_i8(r0.z, mn, inv_sc) << 16) |
                     ((unsigned int)(unsigned char)quant_elem_i8(r0.w, mn, inv_sc) << 24);
        }
        dst4[tid] = packed;
    }
    if (tid + 256u < Kpad4) {
        unsigned int packed = 0;
        if (tid + 256u < K4) {
            packed = ((unsigned int)(unsigned char)quant_elem_i8(r1.x, mn, inv_sc)) |
                     ((unsigned int)(unsigned char)quant_elem_i8(r1.y, mn, inv_sc) << 8) |
                     ((unsigned int)(unsigned char)quant_elem_i8(r1.z, mn, inv_sc) << 16) |
                     ((unsigned int)(unsigned char)quant_elem_i8(r1.w, mn, inv_sc) << 24);
        }
        dst4[tid + 256u] = packed;
    }
}

__global__ void __launch_bounds__(256)
k_im2col_quant_pconv_f16_warp(
    const unsigned short* __restrict__ X,
    signed char* __restrict__ QOut,
    float* __restrict__ QScale,
    float* __restrict__ QCenter,
    unsigned int H, unsigned int W, unsigned int C, unsigned int N1,
    unsigned int K_pad, unsigned int y0, unsigned int rows)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned int m = blockIdx.x * 8u + warp;
    if (m >= rows * W) return;
    int y = (int)(y0 + m / W), x = (int)(m % W);
    unsigned int N1_4 = N1 >> 2, total_f4 = 9u * N1_4, Kpad4 = K_pad >> 2;
    unsigned int* dst4 = reinterpret_cast<unsigned int*>(QOut + (size_t)m * K_pad);

    float4 reg[7];
    float mn = 3.402823466e+38f, mx = -3.402823466e+38f;
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        unsigned int i = lane + r * 32u;
        if (i < total_f4) {
            unsigned int kidx = i / N1_4;
            unsigned int c4 = i - kidx * N1_4;
            int iy = y + (int)(kidx / 3u) - 1;
            int ix = x + (int)(kidx % 3u) - 1;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (iy >= 0 && iy < (int)H && ix >= 0 && ix < (int)W) {
                v = load_h4_as_f4(X + ((size_t)iy * W + ix) * C + c4 * 4u);
            }
            reg[r] = v;
            mn = fminf(mn, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    }
    warp_minmax(mn, mx);
    float sc, inv_sc, center;
    det_quant_scales(mn, mx, sc, inv_sc, center);
    if (lane == 0) { QScale[m] = sc; QCenter[m] = center; }
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        unsigned int i = lane + r * 32u;
        if (i < Kpad4) {
            unsigned int packed = 0;
            if (i < total_f4) {
                float4 v = reg[r];
                packed = ((unsigned int)(unsigned char)quant_elem_i8(v.x, mn, inv_sc)) |
                         ((unsigned int)(unsigned char)quant_elem_i8(v.y, mn, inv_sc) << 8) |
                         ((unsigned int)(unsigned char)quant_elem_i8(v.z, mn, inv_sc) << 16) |
                         ((unsigned int)(unsigned char)quant_elem_i8(v.w, mn, inv_sc) << 24);
            }
            dst4[i] = packed;
        }
    }
}

__global__ void __launch_bounds__(256)
k_merge_quant_pconv_f16_warp(
    const unsigned short* __restrict__ PconvOut,
    const unsigned short* __restrict__ X,
    signed char* __restrict__ QOut,
    float* __restrict__ QScale,
    float* __restrict__ QCenter,
    unsigned int M, unsigned int C, unsigned int N1)
{
    unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned int m = blockIdx.x * 8u + warp;
    if (m >= M) return;
    unsigned int C4 = C >> 2, N1_4 = N1 >> 2;
    const unsigned short* pm = PconvOut + (size_t)m * N1;
    const unsigned short* xm = X + (size_t)m * C;

    float4 reg[4];
    float mn = 3.402823466e+38f, mx = -3.402823466e+38f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        unsigned int k = lane + r * 32u;
        if (k < C4) {
            float4 v = (k < N1_4) ? load_h4_as_f4(pm + k * 4u) : load_h4_as_f4(xm + k * 4u);
            reg[r] = v;
            mn = fminf(mn, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    }
    warp_minmax(mn, mx);
    float sc, inv_sc, center;
    det_quant_scales(mn, mx, sc, inv_sc, center);
    if (lane == 0) { QScale[m] = sc; QCenter[m] = center; }
    unsigned int* dst4 = reinterpret_cast<unsigned int*>(QOut + (size_t)m * C);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        unsigned int k = lane + r * 32u;
        if (k < C4) {
            float4 v = reg[r];
            dst4[k] = ((unsigned int)(unsigned char)quant_elem_i8(v.x, mn, inv_sc)) |
                      ((unsigned int)(unsigned char)quant_elem_i8(v.y, mn, inv_sc) << 8) |
                      ((unsigned int)(unsigned char)quant_elem_i8(v.z, mn, inv_sc) << 16) |
                      ((unsigned int)(unsigned char)quant_elem_i8(v.w, mn, inv_sc) << 24);
        }
    }
}

__global__ void __launch_bounds__(256)
k_pack2x2_quant_f16(
    const unsigned short* __restrict__ In,
    signed char* __restrict__ QOut,
    float* __restrict__ QScale,
    float* __restrict__ QCenter,
    unsigned int H, unsigned int W, unsigned int C)
{
    __shared__ float s_min[8], s_max[8];
    unsigned int Ho = H >> 1, Wo = W >> 1;
    unsigned int m = blockIdx.x;
    if (m >= Ho * Wo) return;
    unsigned int yo = m / Wo, xo = m % Wo;
    unsigned int tid = threadIdx.x;
    unsigned int C4 = C >> 2, K4 = 4u * C4;

    float4 reg[2];
    float mn = 3.402823466e+38f, mx = -3.402823466e+38f;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        unsigned int k = tid + r * 256u;
        if (k < K4) {
            unsigned int sub = k / C4, c4 = k - sub * C4;
            unsigned int sy = yo * 2 + (sub >> 1), sx = xo * 2 + (sub & 1);
            float4 v = load_h4_as_f4(In + ((size_t)sy * W + sx) * C + c4 * 4u);
            reg[r] = v;
            mn = fminf(mn, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    }
    block_minmax_256(mn, mx, s_min, s_max);
    float sc, inv_sc, center;
    det_quant_scales(mn, mx, sc, inv_sc, center);
    if (tid == 0) { QScale[m] = sc; QCenter[m] = center; }
    unsigned int* dst4 = reinterpret_cast<unsigned int*>(QOut + (size_t)m * (4u * C));
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        unsigned int k = tid + r * 256u;
        if (k < K4) {
            float4 v = reg[r];
            dst4[k] = ((unsigned int)(unsigned char)quant_elem_i8(v.x, mn, inv_sc)) |
                      ((unsigned int)(unsigned char)quant_elem_i8(v.y, mn, inv_sc) << 8) |
                      ((unsigned int)(unsigned char)quant_elem_i8(v.z, mn, inv_sc) << 16) |
                      ((unsigned int)(unsigned char)quant_elem_i8(v.w, mn, inv_sc) << 24);
        }
    }
}

__global__ void __launch_bounds__(256)
k_unpack2x2_f16(const unsigned short* __restrict__ In, unsigned short* __restrict__ Out, unsigned int H, unsigned int W, unsigned int C) {
    unsigned int C4 = C >> 2;
    unsigned int total = H * W * 4u * C4;
    unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    unsigned int c4 = idx % C4, rem = idx / C4;
    unsigned int sub = rem & 3u, pix = rem >> 2;
    unsigned int y = pix / W, x = pix % W, Wo = W * 2u;
    reinterpret_cast<uint2*>(Out)[((size_t)(y * 2u + (sub >> 1)) * Wo + (x * 2u + (sub & 1u))) * C4 + c4] =
        reinterpret_cast<const uint2*>(In)[idx];
}

__global__ void __launch_bounds__(128, 6)
k_deconv4x4_up_u8_f16(
    const unsigned short* __restrict__ In, // [H, W_in, 96] FP16
    const float* __restrict__ W,           // [3, 4, 4, 96]
    const float* __restrict__ B,           // [3]
    unsigned int* __restrict__ Out,
    unsigned int H, unsigned int W_in,
    unsigned int orig_w, unsigned int orig_h,
    unsigned int pad_l, unsigned int pad_t,
    unsigned int output_bgra)
{
    __shared__ __align__(8) uint2 sIn[6][10][24]; // ONLY 11.5 KB SMEM -> 6-8 CTAs/SM!
    unsigned int yo0 = blockIdx.y * 8u, xo0 = blockIdx.x * 16u;
    int iy0 = (int)(yo0 >> 1) - 1, ix0 = (int)(xo0 >> 1) - 1;
    unsigned int tid = threadIdx.x;
    for (unsigned int idx = tid; idx < 1440u; idx += 128u) {
        unsigned int c4 = idx % 24u, rem = idx / 24u;
        unsigned int lx = rem % 10u, ly = rem / 10u;
        int iy = iy0 + (int)ly, ix = ix0 + (int)lx;
        uint2 v = make_uint2(0u, 0u);
        if (iy >= 0 && iy < (int)H && ix >= 0 && ix < (int)W_in) {
            v = reinterpret_cast<const uint2*>(In + ((size_t)iy * W_in + ix) * 96u)[c4];
        }
        sIn[ly][lx][c4] = v;
    }
    __syncthreads();

    unsigned int yo = yo0 + (tid >> 4), xo = xo0 + (tid & 15u);
    if (yo < pad_t || yo >= pad_t + orig_h || xo < pad_l || xo >= pad_l + orig_w) return;

    int ky0 = (int)((yo + 1u) & 1u), kx0 = (int)((xo + 1u) & 1u);
    float acc0 = B[0], acc1 = B[1], acc2 = B[2];
    #pragma unroll
    for (int ky = ky0; ky < 4; ky += 2) {
        int sly = (((int)yo + 1 - ky) >> 1) - iy0;
        #pragma unroll
        for (int kx = kx0; kx < 4; kx += 2) {
            int slx = (((int)xo + 1 - kx) >> 1) - ix0;
            const uint2* inp4 = sIn[sly][slx];
            const float4* w0 = reinterpret_cast<const float4*>(W + (((0u * 4u + ky) * 4u + kx) * 96u));
            const float4* w1 = reinterpret_cast<const float4*>(W + (((1u * 4u + ky) * 4u + kx) * 96u));
            const float4* w2 = reinterpret_cast<const float4*>(W + (((2u * 4u + ky) * 4u + kx) * 96u));
            #pragma unroll
            for (int c4 = 0; c4 < 24; ++c4) {
                uint2 raw = inp4[c4];
                float x0 = f16_to_f32((unsigned short)(raw.x & 0xFFFFu));
                float x1 = f16_to_f32((unsigned short)(raw.x >> 16));
                float x2 = f16_to_f32((unsigned short)(raw.y & 0xFFFFu));
                float x3 = f16_to_f32((unsigned short)(raw.y >> 16));
                float4 f0 = w0[c4], f1 = w1[c4], f2 = w2[c4];
                acc0 += x0 * f0.x + x1 * f0.y + x2 * f0.z + x3 * f0.w;
                acc1 += x0 * f1.x + x1 * f1.y + x2 * f1.z + x3 * f1.w;
                acc2 += x0 * f2.x + x1 * f2.y + x2 * f2.z + x3 * f2.w;
            }
        }
    }
    auto to_u8 = [](float v) -> unsigned int {
        if (v <= 0.0f) return 0u;
        if (v >= 1.0f) return 255u;
        return (unsigned int)__float2int_rn(v * 255.0f);
    };
    unsigned int r = to_u8(acc0), g = to_u8(acc1), b = to_u8(acc2);
    Out[(size_t)(yo - pad_t) * orig_w + (xo - pad_l)] = output_bgra
        ? (b | (g << 8) | (r << 16) | 0xFF000000u)
        : (r | (g << 8) | (b << 16) | 0xFF000000u);
}

#endif // !HPCM_ONLY_GEMM

} // extern "C"
