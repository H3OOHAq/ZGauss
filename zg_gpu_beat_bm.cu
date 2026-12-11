// ============================================================================
//  zg_gpu_beat_bm.cu -- Head-to-head GPU benchmark of 3 schemes designed to
//                       beat Box-Muller on RTX 4060 (sm_89):
//
//    Baseline:
//      1) box_muller_opt    -- Optimized Box-Muller (sincosf + log2f + float2)
//      2) zgauss8_dowhile   -- Standard do-while ZGauss8 (with bit-slicing)
//
//    Three New Schemes:
//      3) zgauss8_compact   -- Scheme 1: Single-Pass Warp Compaction ZGauss8
//                              (no do-while loop; 1 draw/iter + exact count)
//      4) zgauss16_compact  -- Scheme 2: Regular 16-gon (98.71% acceptance!)
//                              + Single-Pass Warp Compaction
//      5) ziggurat_gpu      -- Scheme 3: Shared-Memory 256-band GPU Ziggurat
//                              (0 SFU ops on 98.51% fast path + __any_sync)
//
//  Compile with fast-math ON:
//    nvcc -O3 -use_fast_math -arch=sm_89 zg_gpu_beat_bm.cu -o zg_beat_fm.exe
//  Compile with fast-math OFF (IEEE-754 accurate float):
//    nvcc -O3 -arch=sm_89 zg_gpu_beat_bm.cu -o zg_beat_ieee.exe
// ============================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ziggurat_table.h"

#define CUDA_CHECK(call) do {                                          \
    cudaError_t _e = (call);                                           \
    if (_e != cudaSuccess) {                                           \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n",                 \
                     __FILE__, __LINE__, cudaGetErrorString(_e));      \
        std::exit(1);                                                  \
    }                                                                  \
} while (0)

// Device constant tables for Ziggurat & ZGauss16
__constant__ int   c_zig_kn[256];
__constant__ float c_zig_wn[256];
__constant__ float c_zig_fn[257];

// 8-entry rotation table for ZGauss16: cos(w * pi/8), sin(w * pi/8), w = 0..7
__constant__ float c_rot16_c[8] = {
     1.0000000000f,  0.9238795325f,  0.7071067812f,  0.3826834324f,
     0.0000000000f, -0.3826834324f, -0.7071067812f, -0.9238795325f
};
__constant__ float c_rot16_s[8] = {
     0.0000000000f,  0.3826834324f,  0.7071067812f,  0.9238795325f,
     1.0000000000f,  0.9238795325f,  0.7071067812f,  0.3826834324f
};

// ---------------------------------------------------------------------------
//  Shared Hybrid Tausworthe PRNG
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned taus_step(unsigned &z, int S1, int S2,
                                              int S3, unsigned M) {
    unsigned b = (((z << S1) ^ z) >> S2);
    return z = (((z & M) << S3) ^ b);
}

__device__ __forceinline__ unsigned taus_u32(unsigned &z1, unsigned &z2,
                                             unsigned &z3, unsigned &z4) {
    return taus_step(z1, 13, 19, 12, 4294967294UL) ^
           taus_step(z2,  2, 25,  4, 4294967288UL) ^
           taus_step(z3,  3, 11, 17, 4294967280UL) ^
           (z4 = 1664525UL * z4 + 1013904223UL);
}

__device__ __forceinline__ float taus_uniform(unsigned &z1, unsigned &z2,
                                              unsigned &z3, unsigned &z4) {
    return 2.3283064365387e-10f * taus_u32(z1, z2, z3, z4);
}

__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ void taus_seed(unsigned tid, unsigned stream,
                                          unsigned &z1, unsigned &z2,
                                          unsigned &z3, unsigned &z4) {
    unsigned long long h = splitmix64(((unsigned long long)tid << 32) | stream);
    z1 = (unsigned)(h & 0xFFFFFFFFULL);
    z2 = (unsigned)(h >> 32);
    h  = splitmix64(h);
    z3 = (unsigned)(h & 0xFFFFFFFFULL);
    z4 = (unsigned)(h >> 32);
    if (z1 < 128) z1 += 128;
    if (z2 < 128) z2 += 128;
    if (z3 < 128) z3 += 128;
}

// ============================================================================
//  1) Baseline: Optimized Box-Muller (sincosf + log2f + float2)
// ============================================================================
template <bool CHECKSUM>
__global__ void kernel_box_muller_opt(float* __restrict__ output, int n_pairs,
                                      float* __restrict__ checksum,
                                      unsigned long long* __restrict__ emitted) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 1u, z1, z2, z3, z4);

    const float TWO_PI   =  6.28318530717958647692f;
    const float NEG_2LN2 = -1.3862943611198906f;
    float acc = 0.0f;
    unsigned long long cnt = 0;

    for (int idx = tid; idx < n_pairs; idx += total) {
        float u0 = fmaxf(taus_uniform(z1, z2, z3, z4), 1e-7f);
        float u1 = taus_uniform(z1, z2, z3, z4);
        float r  = sqrtf(NEG_2LN2 * log2f(u0));
        float s, c;
        sincosf(TWO_PI * u1, &s, &c);
        float x = r * s, y = r * c;
        if (CHECKSUM) { acc += x * x + y * y; }
        else          { reinterpret_cast<float2*>(output)[idx] = make_float2(x, y); }
        cnt += 2;
    }
    if (CHECKSUM) checksum[tid] = acc;
    emitted[tid] = cnt;
}

// ============================================================================
//  2) Reference: Standard do-while ZGauss8 (with bit-slicing)
// ============================================================================
template <bool CHECKSUM>
__global__ void kernel_zgauss8_dowhile(float* __restrict__ output, int n_pairs,
                                       float* __restrict__ checksum,
                                       unsigned long long* __restrict__ emitted) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 2u, z1, z2, z3, z4);

    const float OCT_BOUND =  0.8535533905932737f;
    const float LOG2_R2   =  0.2284467166702418f;
    const float NEG_2LN2  = -1.3862943611198906f;
    const float R_SQRT2   =  1.4142135623730951f;
    const float R_SQRT2_2 =  0.7071067811865476f;
    const float INV_2P30  =  9.313225746154785e-10f;

    float acc = 0.0f;
    unsigned long long cnt = 0;

    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, s;
        unsigned wi;
        do {
            unsigned r0 = taus_u32(z1, z2, z3, z4);
            wi = r0 >> 30;
            u  = (float)(r0 & 0x3FFFFFFFu) * INV_2P30;
            v  = taus_uniform(z1, z2, z3, z4);
            float adj = (u + v > 1.0f) ? 1.0f : 0.0f;
            u -= adj; v -= adj;
            s = fmaf(u, fmaf(R_SQRT2, v, u), v * v);
        } while (s >= OCT_BOUND || s == 0.0f);
        float scale = sqrtf(fmaxf(NEG_2LN2 * (log2f(s) + LOG2_R2), 0.0f)) * rsqrtf(s);
        float bv = v * R_SQRT2_2;
        float a  = (u + bv) * scale;
        float b  = bv * scale;
        float bs = (wi & 1u) ? -b : b;
        bool  hi = (wi >> 1) != 0u;
        float x = hi ? a : bs, y = hi ? bs : a;
        if (CHECKSUM) { acc += x * x + y * y; }
        else          { reinterpret_cast<float2*>(output)[idx] = make_float2(x, y); }
        cnt += 2;
    }
    if (CHECKSUM) checksum[tid] = acc;
    emitted[tid] = cnt;
}

// ============================================================================
//  3) Scheme 1: Single-Pass Warp Compaction ZGauss8 (NO do-while loop!)
// ============================================================================
template <bool CHECKSUM>
__global__ void kernel_zgauss8_compact(float* __restrict__ output, int n_pairs,
                                       float* __restrict__ checksum,
                                       unsigned long long* __restrict__ emitted) {
    const int tid      = blockIdx.x * blockDim.x + threadIdx.x;
    const int total    = gridDim.x * blockDim.x;
    const int lane     = tid & 31;
    const int warp_id  = tid >> 5;
    const int n_warps  = total >> 5;
    const unsigned lanemask_lt = (1u << lane) - 1u;

    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 3u, z1, z2, z3, z4);

    const float OCT_BOUND =  0.8535533905932737f;
    const float LOG2_R2   =  0.2284467166702418f;
    const float NEG_2LN2  = -1.3862943611198906f;
    const float R_SQRT2   =  1.4142135623730951f;
    const float R_SQRT2_2 =  0.7071067811865476f;
    const float INV_2P30  =  9.313225746154785e-10f;

    // Each warp owns a contiguous slice of output pairs (no atomics needed)
    const int pairs_per_warp = n_pairs / n_warps;
    int warp_cursor = warp_id * pairs_per_warp;
    const int warp_end = warp_cursor + pairs_per_warp;

    // Number of single-pass iterations per thread (for CHECKSUM mode)
    const int iters = pairs_per_warp / 32;

    float acc = 0.0f;
    unsigned long long cnt = 0;

    if (CHECKSUM) {
        #pragma unroll 4
        for (int it = 0; it < iters; ++it) {
            unsigned r0 = taus_u32(z1, z2, z3, z4);
            unsigned wi = r0 >> 30;
            float u = (float)(r0 & 0x3FFFFFFFu) * INV_2P30;
            float v = taus_uniform(z1, z2, z3, z4);
            float adj = (u + v > 1.0f) ? 1.0f : 0.0f;
            u -= adj; v -= adj;
            float s = fmaf(u, fmaf(R_SQRT2, v, u), v * v);
            bool ok = (s < OCT_BOUND && s > 0.0f);
            if (ok) {
                float scale = sqrtf(fmaxf(NEG_2LN2 * (log2f(s) + LOG2_R2), 0.0f)) * rsqrtf(s);
                float bv = v * R_SQRT2_2;
                float a  = (u + bv) * scale;
                float b  = bv * scale;
                float bs = (wi & 1u) ? -b : b;
                bool  hi = (wi >> 1) != 0u;
                float x = hi ? a : bs, y = hi ? bs : a;
                acc += x * x + y * y;
                cnt += 2;
            }
        }
        checksum[tid] = acc;
    } else {
        float2* out2 = reinterpret_cast<float2*>(output);
        while (warp_cursor < warp_end) {
            unsigned r0 = taus_u32(z1, z2, z3, z4);
            unsigned wi = r0 >> 30;
            float u = (float)(r0 & 0x3FFFFFFFu) * INV_2P30;
            float v = taus_uniform(z1, z2, z3, z4);
            float adj = (u + v > 1.0f) ? 1.0f : 0.0f;
            u -= adj; v -= adj;
            float s = fmaf(u, fmaf(R_SQRT2, v, u), v * v);
            bool ok = (s < OCT_BOUND && s > 0.0f);
            unsigned mask = __ballot_sync(0xFFFFFFFFu, ok);
            int n_ok = __popc(mask);
            int rank = __popc(mask & lanemask_lt);
            if (ok && (warp_cursor + rank < warp_end)) {
                float scale = sqrtf(fmaxf(NEG_2LN2 * (log2f(s) + LOG2_R2), 0.0f)) * rsqrtf(s);
                float bv = v * R_SQRT2_2;
                float a  = (u + bv) * scale;
                float b  = bv * scale;
                float bs = (wi & 1u) ? -b : b;
                bool  hi = (wi >> 1) != 0u;
                out2[warp_cursor + rank] = make_float2(hi ? a : bs, hi ? bs : a);
                cnt += 2;
            }
            warp_cursor += n_ok;
        }
    }
    emitted[tid] = cnt;
}

// ============================================================================
//  4) Scheme 2: Regular 16-gon ZGauss16 (98.71% acceptance!) + Single-Pass
// ============================================================================
template <bool CHECKSUM>
__global__ void kernel_zgauss16_compact(float* __restrict__ output, int n_pairs,
                                        float* __restrict__ checksum,
                                        unsigned long long* __restrict__ emitted) {
    const int tid      = blockIdx.x * blockDim.x + threadIdx.x;
    const int total    = gridDim.x * blockDim.x;
    const int lane     = tid & 31;
    const int warp_id  = tid >> 5;
    const int n_warps  = total >> 5;
    const unsigned lanemask_lt = (1u << lane) - 1u;

    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 4u, z1, z2, z3, z4);

    // Regular 16-gon constants:
    //   c16 = cos(pi/8), s16 = sin(pi/8), 2*c16 = 1.8477590650
    //   BOUND16 = cos^2(pi/16) = (1 + cos(pi/8))/2 = 0.9619397663
    //   LOG2_R16_2 = -log2(BOUND16) = 0.0559816231
    const float C16        =  0.9238795325112867f;
    const float S16        =  0.3826834323650898f;
    const float R_SQRT2_2  =  0.7071067811865476f;
    const float TWO_C16    =  1.8477590650225735f;
    const float BOUND16    =  0.9619397662556434f;
    const float LOG2_R16_2 =  0.05598162308206884f;
    const float NEG_2LN2   = -1.3862943611198906f;
    const float INV_2P29   =  1.862645149230957e-9f; // 2^-29

    const int pairs_per_warp = n_pairs / n_warps;
    int warp_cursor = warp_id * pairs_per_warp;
    const int warp_end = warp_cursor + pairs_per_warp;
    const int iters = pairs_per_warp / 32;

    float acc = 0.0f;
    unsigned long long cnt = 0;

    if (CHECKSUM) {
        #pragma unroll 4
        for (int it = 0; it < iters; ++it) {
            unsigned r0 = taus_u32(z1, z2, z3, z4);
            unsigned wi = r0 >> 29; // 0..7
            float u = (float)(r0 & 0x1FFFFFFFu) * INV_2P29;
            float v = taus_uniform(z1, z2, z3, z4);
            float adj = (u + v > 1.0f) ? 1.0f : 0.0f;
            u -= adj; v -= adj;
            float s = fmaf(u, fmaf(TWO_C16, v, u), v * v);
            bool ok = (s < BOUND16 && s > 0.0f);
            if (ok) {
                float scale = sqrtf(fmaxf(NEG_2LN2 * (log2f(s) + LOG2_R16_2), 0.0f)) * rsqrtf(s);
                float a  = fmaf(v, C16, u) * scale;
                float b  = (v * S16) * scale;
                // Register-only branch-free rotation (zero constant-cache serialization)
                unsigned q = wi & 3u;
                float rc = (q == 0u) ? 1.0f : ((q == 1u) ? C16 : ((q == 2u) ? R_SQRT2_2 : S16));
                float rs = (q == 0u) ? 0.0f : ((q == 1u) ? S16 : ((q == 2u) ? R_SQRT2_2 : C16));
                float rx = fmaf(rc, a, -rs * b);
                float ry = fmaf(rs, a,  rc * b);
                bool  hi = (wi >> 2) != 0u;
                float x  = hi ? -ry : rx;
                float y  = hi ?  rx : ry;
                acc += x * x + y * y;
                cnt += 2;
            }
        }
        checksum[tid] = acc;
    } else {
        float2* out2 = reinterpret_cast<float2*>(output);
        while (warp_cursor < warp_end) {
            unsigned r0 = taus_u32(z1, z2, z3, z4);
            unsigned wi = r0 >> 29;
            float u = (float)(r0 & 0x1FFFFFFFu) * INV_2P29;
            float v = taus_uniform(z1, z2, z3, z4);
            float adj = (u + v > 1.0f) ? 1.0f : 0.0f;
            u -= adj; v -= adj;
            float s = fmaf(u, fmaf(TWO_C16, v, u), v * v);
            bool ok = (s < BOUND16 && s > 0.0f);
            unsigned mask = __ballot_sync(0xFFFFFFFFu, ok);
            int n_ok = __popc(mask);
            int rank = __popc(mask & lanemask_lt);
            if (ok && (warp_cursor + rank < warp_end)) {
                float scale = sqrtf(fmaxf(NEG_2LN2 * (log2f(s) + LOG2_R16_2), 0.0f)) * rsqrtf(s);
                float a  = fmaf(v, C16, u) * scale;
                float b  = (v * S16) * scale;
                unsigned q = wi & 3u;
                float rc = (q == 0u) ? 1.0f : ((q == 1u) ? C16 : ((q == 2u) ? R_SQRT2_2 : S16));
                float rs = (q == 0u) ? 0.0f : ((q == 1u) ? S16 : ((q == 2u) ? R_SQRT2_2 : C16));
                float rx = fmaf(rc, a, -rs * b);
                float ry = fmaf(rs, a,  rc * b);
                bool  hi = (wi >> 2) != 0u;
                out2[warp_cursor + rank] = make_float2(hi ? -ry : rx, hi ? rx : ry);
                cnt += 2;
            }
            warp_cursor += n_ok;
        }
    }
    emitted[tid] = cnt;
}

// ============================================================================
//  5) Scheme 3: Shared-Memory 256-Band GPU Ziggurat (0 SFU on 98.51% path!)
// ============================================================================
__device__ __noinline__ float ziggurat_slow_path(
    int s, unsigned idx, unsigned &z1, unsigned &z2, unsigned &z3, unsigned &z4
) {
    const float R_F     = 3.6541528853610092f;
    const float INV_R_F = 1.0f / R_F;
    for (;;) {
        if (idx == 0u) {
            float u, v;
            do {
                u = -logf(fmaxf(taus_uniform(z1, z2, z3, z4), 1e-7f)) * INV_R_F;
                v = -logf(fmaxf(taus_uniform(z1, z2, z3, z4), 1e-7f));
            } while (2.0f * v < u * u);
            return (s < 0) ? -(R_F + u) : (R_F + u);
        }
        float x = (float)s * c_zig_wn[idx];
        float u = taus_uniform(z1, z2, z3, z4);
        if (c_zig_fn[idx] + u * (c_zig_fn[idx + 1] - c_zig_fn[idx]) < expf(-0.5f * x * x)) {
            return x;
        }
        // Rejected (~0.67% total): redraw
        unsigned w = taus_u32(z1, z2, z3, z4);
        idx = w >> 24;
        s   = ((int)(w & 0x00FFFFFFu) ^ 0x00800000) - 0x00800000;
        int a = (s < 0) ? -s : s;
        if (a <= c_zig_kn[idx]) return (float)s * c_zig_wn[idx];
    }
}

template <bool CHECKSUM>
__global__ void kernel_ziggurat_gpu(float* __restrict__ output, int n_pairs,
                                    float* __restrict__ checksum,
                                    unsigned long long* __restrict__ emitted) {
    __shared__ int   s_kn[256];
    __shared__ float s_wn[256];
    if (threadIdx.x < 256) {
        s_kn[threadIdx.x] = c_zig_kn[threadIdx.x];
        s_wn[threadIdx.x] = c_zig_wn[threadIdx.x];
    }
    __syncthreads();

    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 5u, z1, z2, z3, z4);

    float acc = 0.0f;
    unsigned long long cnt = 0;

    // Emit 2 samples per iteration (float2) to match pair-based kernels
    for (int idx = tid; idx < n_pairs; idx += total) {
        unsigned w0   = taus_u32(z1, z2, z3, z4);
        unsigned b0   = w0 >> 24;
        int s0        = ((int)(w0 & 0x00FFFFFFu) ^ 0x00800000) - 0x00800000;
        bool fast0    = (abs(s0) <= s_kn[b0]);
        float x       = fast0 ? ((float)s0 * s_wn[b0]) : 0.0f;
        if (__any_sync(0xFFFFFFFFu, !fast0)) {
            if (!fast0) x = ziggurat_slow_path(s0, b0, z1, z2, z3, z4);
        }

        unsigned w1   = taus_u32(z1, z2, z3, z4);
        unsigned b1   = w1 >> 24;
        int s1        = ((int)(w1 & 0x00FFFFFFu) ^ 0x00800000) - 0x00800000;
        bool fast1    = (abs(s1) <= s_kn[b1]);
        float y       = fast1 ? ((float)s1 * s_wn[b1]) : 0.0f;
        if (__any_sync(0xFFFFFFFFu, !fast1)) {
            if (!fast1) y = ziggurat_slow_path(s1, b1, z1, z2, z3, z4);
        }

        if (CHECKSUM) { acc += x * x + y * y; }
        else          { reinterpret_cast<float2*>(output)[idx] = make_float2(x, y); }
        cnt += 2;
    }
    if (CHECKSUM) checksum[tid] = acc;
    emitted[tid] = cnt;
}

// ============================================================================
//  Validation & Benchmark Harness
// ============================================================================
static bool validate(const char* name, const std::vector<float>& h) {
    int n_pairs = (int)h.size() / 2;
    double sx = 0, sxx = 0, s3 = 0, s4 = 0, s_gt = 0;
    double sx2 = 0, sy2 = 0, sx4 = 0, sy4 = 0, sx2y2 = 0;
    int sec[8] = {0};
    int nan_cnt = 0;
    for (int i = 0; i < n_pairs; ++i) {
        double x = h[2 * i], y = h[2 * i + 1];
        if (!std::isfinite(x) || !std::isfinite(y)) { ++nan_cnt; continue; }
        sx  += x + y;
        sxx += x * x + y * y;
        s3  += x * x * x + y * y * y;
        s4  += x * x * x * x + y * y * y * y;
        if (std::fabs(x) >= std::fabs(y)) s_gt += 1.0;
        double x2 = x * x, y2 = y * y;
        sx2 += x2; sy2 += y2; sx4 += x2 * x2; sy4 += y2 * y2; sx2y2 += x2 * y2;
        double ang = std::atan2(y, x);
        if (ang < 0) ang += 6.283185307179586;
        int b = (int)(ang / (6.283185307179586 / 8.0));
        if (b < 0) b = 0; if (b > 7) b = 7;
        sec[b]++;
    }
    double n    = 2.0 * n_pairs;
    double mean = sx / n;
    double var  = sxx / n - mean * mean;
    double sd   = std::sqrt(var);
    double kurt = (s4 / n) / (var * var) - 3.0;
    double p_gt = s_gt / n_pairs;
    double mx2  = sx2 / n_pairs, my2 = sy2 / n_pairs;
    double cov  = sx2y2 / n_pairs - mx2 * my2;
    double vx2  = sx4 / n_pairs - mx2 * mx2;
    double vy2  = sy4 / n_pairs - my2 * my2;
    double corr = cov / std::sqrt(vx2 * vy2);
    double chi2 = 0.0, exp_s = n_pairs / 8.0;
    for (int b = 0; b < 8; ++b) { double d = sec[b] - exp_s; chi2 += d * d / exp_s; }
    bool ok = (nan_cnt == 0) && (std::fabs(mean) < 0.01) && (std::fabs(sd - 1.0) < 0.01) &&
              (std::fabs(kurt) < 0.05) && (std::fabs(p_gt - 0.5) < 0.01) &&
              (std::fabs(corr) < 0.02) && (chi2 < 25.0);
    std::printf("  %-18s mean=%+.5f sd=%.5f kurt=%+.4f P(|X|>=|Y|)=%.4f corr=%+.4f chi2=%5.2f [%s]\n",
                name, mean, sd, kurt, p_gt, corr, chi2, ok ? "PASS" : "FAIL");
    return ok;
}

struct KernelEntry {
    const char* name;
    void (*run_full)(float*, int, float*, unsigned long long*, int, int);
    void (*run_cksm)(float*, int, float*, unsigned long long*, int, int);
};

#define WRAP(K) \
    static void full_##K(float* o, int np, float* c, unsigned long long* e, int B, int T) { K<false><<<B, T>>>(o, np, c, e); } \
    static void cksm_##K(float* o, int np, float* c, unsigned long long* e, int B, int T) { K<true> <<<B, T>>>(o, np, c, e); }

WRAP(kernel_box_muller_opt)
WRAP(kernel_zgauss8_dowhile)
WRAP(kernel_zgauss8_compact)
WRAP(kernel_zgauss16_compact)
WRAP(kernel_ziggurat_gpu)

int main() {
    // Upload ziggurat tables to constant memory
    int   h_kn[256];
    float h_wn[256], h_fn[257];
    for (int i = 0; i < 256; ++i) { h_kn[i] = ZIG_KN[i]; h_wn[i] = (float)ZIG_WN[i]; }
    for (int i = 0; i < 257; ++i) { h_fn[i] = (float)ZIG_YN[i]; }
    CUDA_CHECK(cudaMemcpyToSymbol(c_zig_kn, h_kn, sizeof(h_kn)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_zig_wn, h_wn, sizeof(h_wn)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_zig_fn, h_fn, sizeof(h_fn)));

    const int THREADS = 256;
    const int BLOCKS  = 24 * 8; // 192 blocks = 1536 warps = 49152 threads
    const int TOTAL_THREADS = BLOCKS * THREADS;
    // Make CHUNK_PAIRS divisible by (n_warps * 32) = TOTAL_THREADS
    const int CHUNK_PAIRS   = (200000000 / TOTAL_THREADS) * TOTAL_THREADS;
    const int CHUNK_SAMPLES = CHUNK_PAIRS * 2; // ~4e8 samples = 1.6 GB
    const int CHUNKS        = 50;              // ~2e10 (20B) samples per trial
    const int TRIALS        = 15;              // 15 interleaved trials (~300B total/kernel)

    KernelEntry kernels[] = {
        {"box_muller_opt",   full_kernel_box_muller_opt,   cksm_kernel_box_muller_opt},
        {"zgauss8_dowhile",  full_kernel_zgauss8_dowhile,  cksm_kernel_zgauss8_dowhile},
        {"zgauss8_compact",  full_kernel_zgauss8_compact,  cksm_kernel_zgauss8_compact},
        {"zgauss16_compact", full_kernel_zgauss16_compact, cksm_kernel_zgauss16_compact},
        {"ziggurat_gpu",     full_kernel_ziggurat_gpu,     cksm_kernel_ziggurat_gpu},
    };
    const int NK = sizeof(kernels) / sizeof(kernels[0]);

    float *d_out = nullptr, *d_ck = nullptr;
    unsigned long long *d_em = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)CHUNK_SAMPLES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ck,  (size_t)TOTAL_THREADS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_em,  (size_t)TOTAL_THREADS * sizeof(unsigned long long)));

    // 1. Validate (make VAL_PAIRS divisible by TOTAL_THREADS)
    const int VAL_PAIRS   = (1000000 / TOTAL_THREADS + 1) * TOTAL_THREADS;
    const int VAL_SAMPLES = VAL_PAIRS * 2;
    std::vector<float> h_val(VAL_SAMPLES);
    std::printf("=== 2D Validation (N = %d samples) ===\n", VAL_SAMPLES);
    bool ok = true;
    for (int k = 0; k < NK; ++k) {
        kernels[k].run_full(d_out, VAL_PAIRS, d_ck, d_em, BLOCKS, THREADS);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_val.data(), d_out, VAL_SAMPLES * sizeof(float), cudaMemcpyDeviceToHost));
        ok &= validate(kernels[k].name, h_val);
    }
    if (!ok) { std::fprintf(stderr, "VALIDATION FAILED!\n"); return 1; }

    // Measure exact emitted sample count per chunk for each kernel in both modes
    std::vector<unsigned long long> h_em(TOTAL_THREADS);
    std::vector<double> samples_full(NK), samples_cksm(NK);
    for (int k = 0; k < NK; ++k) {
        kernels[k].run_full(d_out, CHUNK_PAIRS, d_ck, d_em, BLOCKS, THREADS);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_em.data(), d_em, TOTAL_THREADS * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        unsigned long long s = 0; for (auto v : h_em) s += v;
        samples_full[k] = (double)s * CHUNKS;

        kernels[k].run_cksm(d_out, CHUNK_PAIRS, d_ck, d_em, BLOCKS, THREADS);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_em.data(), d_em, TOTAL_THREADS * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        s = 0; for (auto v : h_em) s += v;
        samples_cksm[k] = (double)s * CHUNKS;
    }

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    std::vector<std::vector<double>> t_full(NK), t_cksm(NK);
    for (int tr = 0; tr < TRIALS; ++tr) {
        for (int k = 0; k < NK; ++k) {
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int c = 0; c < CHUNKS; ++c)
                kernels[k].run_full(d_out, CHUNK_PAIRS, d_ck, d_em, BLOCKS, THREADS);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            t_full[k].push_back((ms * 1e6) / samples_full[k]);

            CUDA_CHECK(cudaEventRecord(ev0));
            for (int c = 0; c < CHUNKS; ++c)
                kernels[k].run_cksm(d_out, CHUNK_PAIRS, d_ck, d_em, BLOCKS, THREADS);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            t_cksm[k].push_back((ms * 1e6) / samples_cksm[k]);
        }
    }

    std::printf("\n=== High-Precision Benchmark (N = %.2e/trial, median [min, max] of %d interleaved trials) ===\n",
                (double)CHUNK_SAMPLES * CHUNKS, TRIALS);
    std::printf("%-18s %28s %28s %14s\n",
                "Kernel", "full ns/s [min, max]", "cksm ns/s [min, max]", "vs Box-Muller");
    double bm_cksm = 0.0;
    for (int k = 0; k < NK; ++k) {
        std::sort(t_full[k].begin(), t_full[k].end());
        std::sort(t_cksm[k].begin(), t_cksm[k].end());
        double mf = t_full[k][TRIALS / 2], minf = t_full[k].front(), maxf = t_full[k].back();
        double mc = t_cksm[k][TRIALS / 2], minc = t_cksm[k].front(), maxc = t_cksm[k].back();
        if (k == 0) bm_cksm = mc;
        double ratio = bm_cksm / mc; // >1.0 means FASTER than Box-Muller!
        std::printf("%-18s %7.5f [%7.5f, %7.5f]   %7.5f [%7.5f, %7.5f]   %6.3fx%s\n",
                    kernels[k].name, mf, minf, maxf, mc, minc, maxc, ratio,
                    (k > 0 && ratio > 1.0) ? " (FASTER!)" : "");
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_ck));
    CUDA_CHECK(cudaFree(d_em));
    return 0;
}
