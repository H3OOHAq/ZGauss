// ============================================================================
//  zg_gpu_opt.cu -- Optimized CUDA kernels for Marsaglia, Box-Muller, ZGauss,
//                   and ZGauss8, benchmarked head-to-head against the baseline
//                   kernels in a single round-robin interleaved sweep.
//
//  Optimizations tested:
//    1. Vectorized float2 coalesced stores (1 x 8B STG.E.64 vs 2 x 4B STG.E).
//    2. Hardware __log2f + rsqrtf prefactor chain (replaces logf / s + sqrtf).
//    3. Bit-sliced integer extraction for ZGauss8 (wi = r >> 30, u from low
//       30 bits -- eliminates *4.0f, F2I, I2F, and subtraction).
//    4. Hardware __sincosf for Box-Muller (single SFU pair vs sinf + cosf).
//    5. Lightweight Philox-4x32-10 PRNG variant for ZGauss8 (zgauss8_philox)
//       to isolate PRNG cost from rejection-loop cost in checksum-only mode.
//
//  Build:
//    nvcc -O3 -use_fast_math -arch=sm_89 zg_gpu_opt.cu -o zg_gpu_opt.exe
// ============================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do {                                          \
    cudaError_t _e = (call);                                           \
    if (_e != cudaSuccess) {                                           \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n",                 \
                     __FILE__, __LINE__, cudaGetErrorString(_e));      \
        std::exit(1);                                                  \
    }                                                                  \
} while (0)

// ---------------------------------------------------------------------------
//  Shared Hybrid Tausworthe PRNG (identical to zg_gpu.cu)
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

// ---------------------------------------------------------------------------
//  Philox-4x32-10 PRNG (cuRAND default): generates 4 u32s per call
// ---------------------------------------------------------------------------
struct Philox4x32 {
    unsigned ctr0, ctr1, key0, key1;
    __device__ __forceinline__ void init(unsigned tid, unsigned stream) {
        ctr0 = 0; ctr1 = 0;
        key0 = tid; key1 = stream;
    }
    __device__ __forceinline__ uint4 next4() {
        unsigned c0 = ctr0++, c1 = ctr1, c2 = 0u, c3 = 0u;
        if (ctr0 == 0u) ++ctr1;
        unsigned k0 = key0, k1 = key1;
        #pragma unroll
        for (int r = 0; r < 10; ++r) {
            unsigned hi0 = __umulhi(0xD2511F53u, c0);
            unsigned lo0 = 0xD2511F53u * c0;
            unsigned hi1 = __umulhi(0xCD9E8D57u, c2);
            unsigned lo1 = 0xCD9E8D57u * c2;
            c0 = hi1 ^ c1 ^ k0;
            c1 = lo1;
            c2 = hi0 ^ c3 ^ k1;
            c3 = lo0;
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        return make_uint4(c0, c1, c2, c3);
    }
};

// Emit helpers
template <bool CHECKSUM>
__device__ __forceinline__ void emit_scalar(float* __restrict__ output, int idx,
                                            float x, float y, float &acc) {
    if (CHECKSUM) {
        acc += x * x + y * y;
    } else {
        output[idx * 2]     = x;
        output[idx * 2 + 1] = y;
    }
}

template <bool CHECKSUM>
__device__ __forceinline__ void emit_vec2(float* __restrict__ output, int idx,
                                          float x, float y, float &acc) {
    if (CHECKSUM) {
        acc += x * x + y * y;
    } else {
        reinterpret_cast<float2*>(output)[idx] = make_float2(x, y);
    }
}

// ============================================================================
//  BASELINE KERNELS (exact match to zg_gpu.cu)
// ============================================================================
template <bool CHECKSUM>
__global__ void kernel_marsaglia_orig(float* __restrict__ output, int n_pairs,
                                      float* __restrict__ checksum) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 1u, z1, z2, z3, z4);
    float acc = 0.0f;
    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, s;
        do {
            u = taus_uniform(z1, z2, z3, z4) * 2.0f - 1.0f;
            v = taus_uniform(z1, z2, z3, z4) * 2.0f - 1.0f;
            s = u * u + v * v;
        } while (s >= 1.0f || s == 0.0f);
        float factor = sqrtf(-2.0f * logf(s) / s);
        emit_scalar<CHECKSUM>(output, idx, u * factor, v * factor, acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

template <bool CHECKSUM>
__global__ void kernel_box_muller_orig(float* __restrict__ output, int n_pairs,
                                       float* __restrict__ checksum) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 2u, z1, z2, z3, z4);
    const float TWO_PI = 6.28318530717958647692f;
    float acc = 0.0f;
    for (int idx = tid; idx < n_pairs; idx += total) {
        float u0 = taus_uniform(z1, z2, z3, z4);
        float u1 = taus_uniform(z1, z2, z3, z4);
        if (u0 < 1e-7f) u0 = 1e-7f;
        float r = sqrtf(-2.0f * logf(u0));
        float theta = TWO_PI * u1;
        emit_scalar<CHECKSUM>(output, idx, r * sinf(theta), r * cosf(theta), acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

template <bool CHECKSUM>
__global__ void kernel_zgauss_orig(float* __restrict__ output, int n_pairs,
                                   float* __restrict__ checksum) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 3u, z1, z2, z3, z4);
    const float LN43        = 0.28768207245178085f;
    const float R_SQRT3_INV = 0.57735026918962576f;
    float acc = 0.0f;
    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, w, s;
        int wi;
        do {
            w  = taus_uniform(z1, z2, z3, z4) * 3.0f;
            v  = taus_uniform(z1, z2, z3, z4);
            wi = (int)w;
            u  = w - (float)wi;
            s  = u * u + v * v - u * v;
        } while (s >= 0.75f || s == 0.0f);
        float rad = -1.5f * (logf(s) + LN43) / s;
        s = sqrtf(fmaxf(rad, 0.0f));
        float x, y;
        if (wi == 0) {
            x =  v * s;
            y = (2.0f * u - v) * R_SQRT3_INV * s;
        } else if (wi == 1) {
            x = -v * s;
            y = (2.0f * u - v) * R_SQRT3_INV * s;
        } else {
            x = (u - v) * s;
            y = (-u - v) * R_SQRT3_INV * s;
        }
        emit_scalar<CHECKSUM>(output, idx, x, y, acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

template <bool CHECKSUM>
__global__ void kernel_zgauss8_orig(float* __restrict__ output, int n_pairs,
                                    float* __restrict__ checksum) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 4u, z1, z2, z3, z4);
    const float OCT_BOUND = 0.8535533905932737f;
    const float OCT_LOG   = 0.15834718382037496f;
    const float R_SQRT2   = 1.4142135623730951f;
    const float R_SQRT2_2 = 0.7071067811865476f;
    float acc = 0.0f;
    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, w, s;
        do {
            w = taus_uniform(z1, z2, z3, z4) * 4.0f;
            v = taus_uniform(z1, z2, z3, z4);
            u = w - (float)(int)w;
            float adj = (u + v > 1.0f) ? 1.0f : 0.0f;
            u -= adj;
            v -= adj;
            s = u * u + v * v + R_SQRT2 * u * v;
        } while (s >= OCT_BOUND || s == 0.0f);
        float rad = -2.0f * (logf(s) + OCT_LOG) / s;
        s = sqrtf(fmaxf(rad, 0.0f));
        float a = (u + v * R_SQRT2_2) * s;
        float b = v * R_SQRT2_2 * s;
        int wi = (int)w;
        const float bsign = 1.0f - 2.0f * (float)(wi & 1);
        const float bs    = b * bsign;
        const bool  hi    = (wi >> 1) != 0;
        emit_scalar<CHECKSUM>(output, idx, hi ? a : bs, hi ? bs : a, acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

// ============================================================================
//  OPTIMIZED KERNELS (float2 coalesced stores + __log2f/rsqrtf + bit-slicing)
// ============================================================================
template <bool CHECKSUM>
__global__ void kernel_marsaglia_opt(float* __restrict__ output, int n_pairs,
                                     float* __restrict__ checksum) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 11u, z1, z2, z3, z4);
    const float NEG_2LN2 = -1.3862943611198906f; // -2 * ln(2)
    float acc = 0.0f;
    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, s;
        do {
            u = taus_uniform(z1, z2, z3, z4) * 2.0f - 1.0f;
            v = taus_uniform(z1, z2, z3, z4) * 2.0f - 1.0f;
            s = fmaf(u, u, v * v);
        } while (s >= 1.0f || s == 0.0f);
        float factor = sqrtf(fmaxf(NEG_2LN2 * __log2f(s), 0.0f)) * rsqrtf(s);
        emit_vec2<CHECKSUM>(output, idx, u * factor, v * factor, acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

template <bool CHECKSUM>
__global__ void kernel_box_muller_opt(float* __restrict__ output, int n_pairs,
                                      float* __restrict__ checksum) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 12u, z1, z2, z3, z4);
    const float TWO_PI   = 6.28318530717958647692f;
    const float NEG_2LN2 = -1.3862943611198906f;
    float acc = 0.0f;
    for (int idx = tid; idx < n_pairs; idx += total) {
        float u0 = fmaxf(taus_uniform(z1, z2, z3, z4), 1e-7f);
        float u1 = taus_uniform(z1, z2, z3, z4);
        float r  = sqrtf(NEG_2LN2 * __log2f(u0));
        float s, c;
        __sincosf(TWO_PI * u1, &s, &c);
        emit_vec2<CHECKSUM>(output, idx, r * s, r * c, acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

template <bool CHECKSUM>
__global__ void kernel_zgauss_opt(float* __restrict__ output, int n_pairs,
                                  float* __restrict__ checksum) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 13u, z1, z2, z3, z4);
    // -1.5 * (ln(s) + ln(4/3)) = -1.5 * ln(2) * (log2(s) + log2(4/3))
    const float NEG_1P5_LN2 = -1.0397207708399179f;
    const float LOG2_4_3    =  0.4150374992788438f;
    const float R_SQRT3_INV =  0.57735026918962576f;
    float acc = 0.0f;
    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, w, s;
        int wi;
        do {
            w  = taus_uniform(z1, z2, z3, z4) * 3.0f;
            v  = taus_uniform(z1, z2, z3, z4);
            wi = (int)w;
            u  = w - (float)wi;
            s  = fmaf(u, u - v, v * v);
        } while (s >= 0.75f || s == 0.0f);
        float scale = sqrtf(fmaxf(NEG_1P5_LN2 * (__log2f(s) + LOG2_4_3), 0.0f)) * rsqrtf(s);
        // Branch-free 3-way mapping:
        // wi=0: (v, (2u-v)/sqrt3); wi=1: (-v, (2u-v)/sqrt3); wi=2: (u-v, (-u-v)/sqrt3)
        const bool is2 = (wi == 2);
        const float x_raw = is2 ? (u - v) : ((wi == 0) ? v : -v);
        const float y_raw = is2 ? (-u - v) : fmaf(2.0f, u, -v);
        emit_vec2<CHECKSUM>(output, idx, x_raw * scale, y_raw * (R_SQRT3_INV * scale), acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

template <bool CHECKSUM>
__global__ void kernel_zgauss8_opt(float* __restrict__ output, int n_pairs,
                                   float* __restrict__ checksum) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 14u, z1, z2, z3, z4);
    const float OCT_BOUND  =  0.8535533905932737f;  // (2+sqrt(2))/4
    const float LOG2_R2    =  0.2284467166702418f;  // -log2((2+sqrt(2))/4)
    const float NEG_2LN2   = -1.3862943611198906f;  // -2*ln(2)
    const float R_SQRT2    =  1.4142135623730951f;  // sqrt(2)
    const float R_SQRT2_2  =  0.7071067811865476f;  // sqrt(2)/2
    const float INV_2P30   =  9.313225746154785e-10f; // 2^-30
    float acc = 0.0f;
    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, s;
        unsigned wi;
        do {
            // Bit-slice top 2 bits for wi in {0,1,2,3}, low 30 bits for u in [0,1)
            unsigned r0 = taus_u32(z1, z2, z3, z4);
            wi = r0 >> 30;
            u  = (float)(r0 & 0x3FFFFFFFu) * INV_2P30;
            v  = taus_uniform(z1, z2, z3, z4);
            float adj = (u + v > 1.0f) ? 1.0f : 0.0f;
            u -= adj;
            v -= adj;
            s = fmaf(u, fmaf(R_SQRT2, v, u), v * v);
        } while (s >= OCT_BOUND || s == 0.0f);
        float scale = sqrtf(fmaxf(NEG_2LN2 * (__log2f(s) + LOG2_R2), 0.0f)) * rsqrtf(s);
        float bv = v * R_SQRT2_2;
        float a  = (u + bv) * scale;
        float b  = bv * scale;
        float bs = (wi & 1u) ? -b : b;
        bool  hi = (wi >> 1) != 0u;
        emit_vec2<CHECKSUM>(output, idx, hi ? a : bs, hi ? bs : a, acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

template <bool CHECKSUM>
__global__ void kernel_zgauss8_philox(float* __restrict__ output, int n_pairs,
                                      float* __restrict__ checksum) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    Philox4x32 rng;
    rng.init((unsigned)tid, 15u);
    const float OCT_BOUND  =  0.8535533905932737f;
    const float LOG2_R2    =  0.2284467166702418f;
    const float NEG_2LN2   = -1.3862943611198906f;
    const float R_SQRT2    =  1.4142135623730951f;
    const float R_SQRT2_2  =  0.7071067811865476f;
    const float INV_2P30   =  9.313225746154785e-10f;
    const float INV_2P32   =  2.3283064365386963e-10f;
    float acc = 0.0f;
    // Buffer 4 u32s from Philox (enough for 2 candidate draws per Philox call)
    uint4 buf = rng.next4();
    int half = 0;
    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, s;
        unsigned wi;
        do {
            unsigned r0, r1;
            if (half == 0) {
                r0 = buf.x; r1 = buf.y; half = 1;
            } else {
                r0 = buf.z; r1 = buf.w; half = 0;
                buf = rng.next4();
            }
            wi = r0 >> 30;
            u  = (float)(r0 & 0x3FFFFFFFu) * INV_2P30;
            v  = (float)r1 * INV_2P32;
            float adj = (u + v > 1.0f) ? 1.0f : 0.0f;
            u -= adj;
            v -= adj;
            s = fmaf(u, fmaf(R_SQRT2, v, u), v * v);
        } while (s >= OCT_BOUND || s == 0.0f);
        float scale = sqrtf(fmaxf(NEG_2LN2 * (__log2f(s) + LOG2_R2), 0.0f)) * rsqrtf(s);
        float bv = v * R_SQRT2_2;
        float a  = (u + bv) * scale;
        float b  = bv * scale;
        float bs = (wi & 1u) ? -b : b;
        bool  hi = (wi >> 1) != 0u;
        emit_vec2<CHECKSUM>(output, idx, hi ? a : bs, hi ? bs : a, acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

// ============================================================================
//  2D Pair-Statistics Validation
// ============================================================================
static bool validate_pairs(const char* name, const std::vector<float>& h) {
    int n_pairs = (int)h.size() / 2;
    double sx = 0, sxx = 0, s_gt = 0;
    double sx2 = 0, sy2 = 0, sx4 = 0, sy4 = 0, sx2y2 = 0;
    int sec[8] = {0};
    int nan_cnt = 0;
    for (int i = 0; i < n_pairs; ++i) {
        double x = h[2 * i], y = h[2 * i + 1];
        if (!std::isfinite(x) || !std::isfinite(y)) { ++nan_cnt; continue; }
        sx += x + y;
        sxx += x * x + y * y;
        if (std::fabs(x) >= std::fabs(y)) s_gt += 1.0;
        double x2 = x * x, y2 = y * y;
        sx2 += x2; sy2 += y2; sx4 += x2 * x2; sy4 += y2 * y2; sx2y2 += x2 * y2;
        double ang = std::atan2(y, x);
        if (ang < 0) ang += 6.283185307179586;
        int b = (int)(ang / (6.283185307179586 / 8.0));
        if (b < 0) b = 0; if (b > 7) b = 7;
        sec[b]++;
    }
    double n = 2.0 * n_pairs;
    double mean = sx / n;
    double sd   = std::sqrt(sxx / n - mean * mean);
    double p_gt = s_gt / n_pairs;
    double mx2 = sx2 / n_pairs, my2 = sy2 / n_pairs;
    double cov = sx2y2 / n_pairs - mx2 * my2;
    double vx2 = sx4 / n_pairs - mx2 * mx2;
    double vy2 = sy4 / n_pairs - my2 * my2;
    double corr = cov / std::sqrt(vx2 * vy2);
    double chi2_sec = 0.0, exp_sec = n_pairs / 8.0;
    for (int b = 0; b < 8; ++b) {
        double d = sec[b] - exp_sec;
        chi2_sec += d * d / exp_sec;
    }
    bool ok = (nan_cnt == 0) && (std::fabs(mean) < 0.01) && (std::fabs(sd - 1.0) < 0.01) &&
              (std::fabs(p_gt - 0.5) < 0.01) && (std::fabs(corr) < 0.02) && (chi2_sec < 25.0);
    std::printf("  %-18s mean=%+.5f sd=%.5f P(|X|>=|Y|)=%.4f corr(X2,Y2)=%+.4f sec_chi2=%5.2f nan=%d [%s]\n",
                name, mean, sd, p_gt, corr, chi2_sec, nan_cnt, ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
//  Interleaved Benchmark Harness
// ============================================================================
struct KernelEntry {
    const char* name;
    void (*launch_full)(float*, int, float*, int, int);
    void (*launch_cksm)(float*, int, float*, int, int);
};

#define MAKE_WRAPPERS(K) \
    static void run_full_##K(float* o, int np, float* c, int B, int T) { K<false><<<B, T>>>(o, np, c); } \
    static void run_cksm_##K(float* o, int np, float* c, int B, int T) { K<true> <<<B, T>>>(o, np, c); }

MAKE_WRAPPERS(kernel_marsaglia_orig)
MAKE_WRAPPERS(kernel_marsaglia_opt)
MAKE_WRAPPERS(kernel_box_muller_orig)
MAKE_WRAPPERS(kernel_box_muller_opt)
MAKE_WRAPPERS(kernel_zgauss_orig)
MAKE_WRAPPERS(kernel_zgauss_opt)
MAKE_WRAPPERS(kernel_zgauss8_orig)
MAKE_WRAPPERS(kernel_zgauss8_opt)
MAKE_WRAPPERS(kernel_zgauss8_philox)

int main() {
    const int THREADS = 256;
    const int BLOCKS  = 24 * 8; // 8 blocks per SM on RTX 4060 (24 SMs)
    const int CHUNK_SAMPLES = 400000000; // 4e8 samples = 1.6 GB
    const int CHUNK_PAIRS   = CHUNK_SAMPLES / 2;
    const int CHUNKS        = 10;        // 4e9 samples per trial (fast & DRAM-bound)
    const int TRIALS        = 11;        // 11 interleaved trials -> median
    const double TOTAL_SAMPLES = (double)CHUNK_SAMPLES * CHUNKS;

    KernelEntry kernels[] = {
        {"marsaglia_orig",  run_full_kernel_marsaglia_orig,  run_cksm_kernel_marsaglia_orig},
        {"marsaglia_opt",   run_full_kernel_marsaglia_opt,   run_cksm_kernel_marsaglia_opt},
        {"box_muller_orig", run_full_kernel_box_muller_orig, run_cksm_kernel_box_muller_orig},
        {"box_muller_opt",  run_full_kernel_box_muller_opt,  run_cksm_kernel_box_muller_opt},
        {"zgauss_orig",     run_full_kernel_zgauss_orig,     run_cksm_kernel_zgauss_orig},
        {"zgauss_opt",      run_full_kernel_zgauss_opt,      run_cksm_kernel_zgauss_opt},
        {"zgauss8_orig",    run_full_kernel_zgauss8_orig,    run_cksm_kernel_zgauss8_orig},
        {"zgauss8_opt",     run_full_kernel_zgauss8_opt,     run_cksm_kernel_zgauss8_opt},
        {"zgauss8_philox",  run_full_kernel_zgauss8_philox,  run_cksm_kernel_zgauss8_philox},
    };
    const int NK = sizeof(kernels) / sizeof(kernels[0]);

    float *d_out = nullptr, *d_ck = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)CHUNK_SAMPLES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ck,  (size_t)(BLOCKS * THREADS) * sizeof(float)));

    // 1. Validate 2D pair statistics for all optimized kernels
    std::printf("=== 2D Pair Validation (N = 2,000,000 samples) ===\n");
    const int VAL_SAMPLES = 2000000;
    std::vector<float> h_val(VAL_SAMPLES);
    bool all_ok = true;
    for (int k = 0; k < NK; ++k) {
        kernels[k].launch_full(d_out, VAL_SAMPLES / 2, d_ck, BLOCKS, THREADS);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_val.data(), d_out, VAL_SAMPLES * sizeof(float), cudaMemcpyDeviceToHost));
        all_ok &= validate_pairs(kernels[k].name, h_val);
    }
    if (!all_ok) {
        std::fprintf(stderr, "VALIDATION FAILED!\n");
        return 1;
    }

    // Warmup
    for (int k = 0; k < NK; ++k) {
        kernels[k].launch_full(d_out, CHUNK_PAIRS, d_ck, BLOCKS, THREADS);
        kernels[k].launch_cksm(d_out, CHUNK_PAIRS, d_ck, BLOCKS, THREADS);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // 2. Round-robin interleaved sweep: full-write and checksum-only
    std::vector<std::vector<double>> t_full(NK), t_cksm(NK);
    for (int tr = 0; tr < TRIALS; ++tr) {
        for (int k = 0; k < NK; ++k) {
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int c = 0; c < CHUNKS; ++c)
                kernels[k].launch_full(d_out, CHUNK_PAIRS, d_ck, BLOCKS, THREADS);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            t_full[k].push_back((ms * 1e6) / TOTAL_SAMPLES);

            CUDA_CHECK(cudaEventRecord(ev0));
            for (int c = 0; c < CHUNKS; ++c)
                kernels[k].launch_cksm(d_out, CHUNK_PAIRS, d_ck, BLOCKS, THREADS);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            t_cksm[k].push_back((ms * 1e6) / TOTAL_SAMPLES);
        }
    }

    std::printf("\n=== Head-to-Head GPU Benchmark (N = 4e9, median of %d interleaved trials) ===\n", TRIALS);
    std::printf("%-18s %12s %12s %12s %12s\n", "Kernel", "full(ns/s)", "BW(GB/s)", "cksm(ns/s)", "arith_gain");
    double orig_cksm[4] = {0};
    for (int k = 0; k < NK; ++k) {
        std::sort(t_full[k].begin(), t_full[k].end());
        std::sort(t_cksm[k].begin(), t_cksm[k].end());
        double mf = t_full[k][TRIALS / 2];
        double mc = t_cksm[k][TRIALS / 2];
        double bw = 4.0 / mf; // GB/s
        int fam = (k < 8) ? (k / 2) : 3;
        if (k < 8 && (k % 2 == 0)) {
            orig_cksm[fam] = mc;
            std::printf("%-18s %12.5f %12.1f %12.5f %12s\n", kernels[k].name, mf, bw, mc, "baseline");
        } else {
            double spd = orig_cksm[fam] / mc;
            std::printf("%-18s %12.5f %12.1f %12.5f %11.2fx\n", kernels[k].name, mf, bw, mc, spd);
        }
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_ck));
    return 0;
}
