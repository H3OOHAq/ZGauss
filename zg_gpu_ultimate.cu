// ============================================================================
//  zg_gpu_ultimate.cu -- Ultimate optimization verification for ZGauss8:
//    Trick #1: Algebraic elimination (bv = v/sqrt(2), a0 = u + bv, s = a0^2 + bv^2)
//    Trick #2: IEEE-754 bit-packing + merged fold (u1, v1 in [1,2), shift = 1 or 2)
//    Trick #3: 100% branch-free pipeline (zero if(ok) BSSY/BSYNC barriers)
//              + bitwise XOR sign flip + 32-bit accepted counter
//    Trick #4: Ultra-lightweight Xoshiro128+ PRNG (isolating SFU floor)
//    Trick #5: Double-precision (FP64) comparison vs Box-Muller
//
//  Build:
//    nvcc -O3 -use_fast_math -arch=sm_89 zg_gpu_ultimate.cu -o zg_ult_fm.exe
//    nvcc -O3 -arch=sm_89 zg_gpu_ultimate.cu -o zg_ult_ieee.exe
// ============================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
//  PRNG 1: Hybrid Tausworthe (baseline PRNG from paper)
// ---------------------------------------------------------------------------
struct TausPRNG {
    unsigned z1, z2, z3, z4;
    __device__ __forceinline__ static unsigned step(unsigned &z, int S1, int S2, int S3, unsigned M) {
        unsigned b = (((z << S1) ^ z) >> S2);
        return z = (((z & M) << S3) ^ b);
    }
    __device__ __forceinline__ static unsigned long long sm64(unsigned long long x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }
    __device__ __forceinline__ void init(unsigned tid, unsigned stream) {
        unsigned long long h = sm64(((unsigned long long)tid << 32) | stream);
        z1 = (unsigned)(h & 0xFFFFFFFFULL); z2 = (unsigned)(h >> 32);
        h  = sm64(h);
        z3 = (unsigned)(h & 0xFFFFFFFFULL); z4 = (unsigned)(h >> 32);
        if (z1 < 128) z1 += 128;
        if (z2 < 128) z2 += 128;
        if (z3 < 128) z3 += 128;
    }
    __device__ __forceinline__ unsigned next_u32() {
        return step(z1, 13, 19, 12, 4294967294UL) ^
               step(z2,  2, 25,  4, 4294967288UL) ^
               step(z3,  3, 11, 17, 4294967280UL) ^
               (z4 = 1664525UL * z4 + 1013904223UL);
    }
    __device__ __forceinline__ unsigned long long next_u64() {
        unsigned lo = next_u32(), hi = next_u32();
        return ((unsigned long long)hi << 32) | lo;
    }
};

// ---------------------------------------------------------------------------
//  PRNG 2: Xoshiro128++ (ultra-lightweight, 2^128-1 period, passes BigCrush)
// ---------------------------------------------------------------------------
struct Xoshiro128PP {
    unsigned s0, s1, s2, s3;
    __device__ __forceinline__ static unsigned rotl(unsigned x, int k) {
        return (x << k) | (x >> (32 - k));
    }
    __device__ __forceinline__ void init(unsigned tid, unsigned stream) {
        unsigned long long h = TausPRNG::sm64(((unsigned long long)tid << 32) | stream);
        s0 = (unsigned)(h & 0xFFFFFFFFULL); s1 = (unsigned)(h >> 32);
        h  = TausPRNG::sm64(h);
        s2 = (unsigned)(h & 0xFFFFFFFFULL); s3 = (unsigned)(h >> 32);
        if ((s0 | s1 | s2 | s3) == 0u) s0 = 1u;
    }
    __device__ __forceinline__ unsigned next_u32() {
        unsigned res = rotl(s0 + s3, 7) + s0;
        unsigned t = s1 << 9;
        s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3;
        s2 ^= t;
        s3 = rotl(s3, 11);
        return res;
    }
    __device__ __forceinline__ unsigned long long next_u64() {
        unsigned lo = next_u32(), hi = next_u32();
        return ((unsigned long long)hi << 32) | lo;
    }
};

// ============================================================================
//  FLOAT KERNELS (Checksum-only / In-situ arithmetic benchmark + validation)
// ============================================================================
template <typename PRNG, bool VALIDATE>
__global__ void kernel_bm_bitpack(float* __restrict__ out, int iters,
                                  float* __restrict__ cksm,
                                  unsigned long long* __restrict__ emitted) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    PRNG rng;
    rng.init((unsigned)tid, 1u);

    const float TWO_PI   =  6.28318530717958647692f;
    const float NEG_2LN2 = -1.3862943611198906f;
    float acc = 0.0f;
    unsigned cnt = 0u;
    float2* out2 = reinterpret_cast<float2*>(out);
    const int base = tid * iters;

    #pragma unroll 4
    for (int it = 0; it < iters; ++it) {
        unsigned r0 = rng.next_u32();
        unsigned r1 = rng.next_u32();
        float u0 = fmaxf(__uint_as_float((r0 & 0x007FFFFFu) | 0x3F800000u) - 1.0f, 1e-7f);
        float u1 = __uint_as_float((r1 & 0x007FFFFFu) | 0x3F800000u) - 1.0f;
        float r  = sqrtf(NEG_2LN2 * log2f(u0));
        float s, c;
        sincosf(TWO_PI * u1, &s, &c);
        float x = r * s, y = r * c;
        if (VALIDATE) out2[base + it] = make_float2(x, y);
        else          acc = fmaf(x, x, fmaf(y, y, acc));
        cnt += 2u;
    }
    if (!VALIDATE) cksm[tid] = acc;
    emitted[tid] = (unsigned long long)cnt;
}

template <typename PRNG, bool VALIDATE>
__global__ void kernel_zg8_branchfree(float* __restrict__ out, int iters,
                                      float* __restrict__ cksm,
                                      unsigned long long* __restrict__ emitted) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    PRNG rng;
    rng.init((unsigned)tid, 2u);

    const float OCT_BOUND =  0.8535533905932737f;
    const float LOG2_R2   =  0.2284467166702418f;
    const float NEG_2LN2  = -1.3862943611198906f;
    const float R_SQRT2_2 =  0.7071067811865476f;

    float acc = 0.0f;
    unsigned cnt = 0u;
    float2* out2 = reinterpret_cast<float2*>(out);
    int out_pos = tid * iters;

    #pragma unroll 4
    for (int it = 0; it < iters; ++it) {
        unsigned r0 = rng.next_u32();
        unsigned r1 = rng.next_u32();

        // Trick #2: IEEE-754 bit-packing + merged triangle fold (0 I2F, 0 FMUL)
        float u1 = __uint_as_float((r0 & 0x007FFFFFu) | 0x3F800000u);
        float v1 = __uint_as_float((r1 & 0x007FFFFFu) | 0x3F800000u);
        float shift = (u1 + v1 > 3.0f) ? 2.0f : 1.0f;
        float u = u1 - shift;
        float v = v1 - shift;

        // Trick #1: Algebraic elimination s = a0^2 + bv^2
        float bv = v * R_SQRT2_2;
        float a0 = u + bv;
        float s  = fmaf(a0, a0, bv * bv);

        // Trick #3: 100% branch-free pipeline (zero if(ok) control barrier!)
        bool  ok     = (s < OCT_BOUND && s > 0.0f);
        float s_safe = fmaxf(s, 1e-30f);
        float scale  = sqrtf(fmaxf(NEG_2LN2 * (log2f(s_safe) + LOG2_R2), 0.0f)) * rsqrtf(s_safe);
        scale = ok ? scale : 0.0f;

        float a  = a0 * scale;
        float b  = bv * scale;
        unsigned sign_bit = (r0 << 1) & 0x80000000u; // bit 30 of r0
        float bs = __uint_as_float(__float_as_uint(b) ^ sign_bit);
        bool  hi = (r0 >> 31) != 0u;                 // bit 31 of r0
        float x  = hi ? a : bs;
        float y  = hi ? bs : a;

        if (VALIDATE) {
            if (ok) out2[out_pos++] = make_float2(x, y);
        } else {
            acc = fmaf(x, x, fmaf(y, y, acc));
        }
        cnt += ok ? 2u : 0u;
    }
    if (!VALIDATE) cksm[tid] = acc;
    emitted[tid] = (unsigned long long)cnt;
}

// ============================================================================
//  DOUBLE (FP64) KERNELS
// ============================================================================
template <typename PRNG, bool VALIDATE>
__global__ void kernel_bm_fp64(float* __restrict__ out, int iters,
                               double* __restrict__ cksm,
                               unsigned long long* __restrict__ emitted) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    PRNG rng;
    rng.init((unsigned)tid, 11u);

    const double TWO_PI = 6.283185307179586476925286766559;
    double acc = 0.0;
    unsigned cnt = 0u;
    float2* out2 = reinterpret_cast<float2*>(out);
    const int base = tid * iters;

    for (int it = 0; it < iters; ++it) {
        unsigned long long r0 = rng.next_u64();
        unsigned long long r1 = rng.next_u64();
        double u0 = fmax(__longlong_as_double((r0 & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL) - 1.0, 1e-15);
        double u1 = __longlong_as_double((r1 & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL) - 1.0;
        double r  = sqrt(-2.0 * log(u0));
        double s, c;
        sincos(TWO_PI * u1, &s, &c);
        double x = r * s, y = r * c;
        if (VALIDATE) out2[base + it] = make_float2((float)x, (float)y);
        else          acc = fma(x, x, fma(y, y, acc));
        cnt += 2u;
    }
    if (!VALIDATE) cksm[tid] = acc;
    emitted[tid] = (unsigned long long)cnt;
}

template <typename PRNG, bool VALIDATE>
__global__ void kernel_zg8_branchfree_fp64(float* __restrict__ out, int iters,
                                           double* __restrict__ cksm,
                                           unsigned long long* __restrict__ emitted) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    PRNG rng;
    rng.init((unsigned)tid, 12u);

    const double OCT_BOUND = 0.85355339059327376220;
    const double OCT_LOG   = 0.15834718382037495727;
    const double R_SQRT2_2 = 0.70710678118654752440;

    double acc = 0.0;
    unsigned cnt = 0u;
    float2* out2 = reinterpret_cast<float2*>(out);
    int out_pos = tid * iters;

    for (int it = 0; it < iters; ++it) {
        unsigned long long r0 = rng.next_u64();
        unsigned long long r1 = rng.next_u64();

        double u1 = __longlong_as_double((r0 & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL);
        double v1 = __longlong_as_double((r1 & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL);
        double shift = (u1 + v1 > 3.0) ? 2.0 : 1.0;
        double u = u1 - shift;
        double v = v1 - shift;

        double bv = v * R_SQRT2_2;
        double a0 = u + bv;
        double s  = fma(a0, a0, bv * bv);

        bool   ok     = (s < OCT_BOUND && s > 0.0);
        double s_safe = fmax(s, 1e-300);
        double scale  = ok ? sqrt(fmax(-2.0 * (log(s_safe) + OCT_LOG) / s_safe, 0.0)) : 0.0;

        double a = a0 * scale;
        double b = bv * scale;
        unsigned long long sign_bit = (r0 << 1) & 0x8000000000000000ULL;
        double bs = __longlong_as_double(__double_as_longlong(b) ^ sign_bit);
        bool   hi = (r0 >> 63) != 0ULL;
        double x  = hi ? a : bs;
        double y  = hi ? bs : a;

        if (VALIDATE) {
            if (ok) out2[out_pos++] = make_float2((float)x, (float)y);
        } else {
            acc = fma(x, x, fma(y, y, acc));
        }
        cnt += ok ? 2u : 0u;
    }
    if (!VALIDATE) cksm[tid] = acc;
    emitted[tid] = (unsigned long long)cnt;
}

// ---------------------------------------------------------------------------
//  Validation helper
// ---------------------------------------------------------------------------
static bool validate_buf(const char* name, const std::vector<float>& h,
                         const std::vector<unsigned long long>& em, int iters_per_tid) {
    double sx = 0, sxx = 0, s4 = 0, s_gt = 0;
    double sx2 = 0, sy2 = 0, sx4 = 0, sy4 = 0, sx2y2 = 0;
    int sec[8] = {0};
    long long n_pairs = 0;
    int nan_cnt = 0;
    int n_threads = (int)em.size();
    for (int t = 0; t < n_threads; ++t) {
        int np = (int)(em[t] / 2);
        int base = t * iters_per_tid;
        for (int j = 0; j < np; ++j) {
            double x = h[2 * (base + j)], y = h[2 * (base + j) + 1];
            if (!std::isfinite(x) || !std::isfinite(y)) { ++nan_cnt; continue; }
            ++n_pairs;
            sx += x + y; sxx += x * x + y * y;
            s4 += x * x * x * x + y * y * y * y;
            if (std::fabs(x) >= std::fabs(y)) s_gt += 1.0;
            double x2 = x * x, y2 = y * y;
            sx2 += x2; sy2 += y2; sx4 += x2 * x2; sy4 += y2 * y2; sx2y2 += x2 * y2;
            double ang = std::atan2(y, x); if (ang < 0) ang += 6.283185307179586;
            int b = (int)(ang / (6.283185307179586 / 8.0));
            if (b < 0) b = 0; if (b > 7) b = 7;
            sec[b]++;
        }
    }
    double n = 2.0 * n_pairs;
    double mean = sx / n, var = sxx / n - mean * mean, sd = std::sqrt(var);
    double kurt = (s4 / n) / (var * var) - 3.0;
    double p_gt = s_gt / n_pairs;
    double mx2 = sx2 / n_pairs, my2 = sy2 / n_pairs;
    double cov = sx2y2 / n_pairs - mx2 * my2;
    double vx2 = sx4 / n_pairs - mx2 * mx2, vy2 = sy4 / n_pairs - my2 * my2;
    double corr = cov / std::sqrt(vx2 * vy2);
    double chi2 = 0.0, exp_s = n_pairs / 8.0;
    for (int b = 0; b < 8; ++b) { double d = sec[b] - exp_s; chi2 += d * d / exp_s; }
    bool ok = (nan_cnt == 0) && (std::fabs(mean) < 0.01) && (std::fabs(sd - 1.0) < 0.01) &&
              (std::fabs(kurt) < 0.05) && (std::fabs(p_gt - 0.5) < 0.01) &&
              (std::fabs(corr) < 0.02) && (chi2 < 25.0);
    std::printf("  %-26s mean=%+.5f sd=%.5f kurt=%+.4f P(|X|>=|Y|)=%.4f corr=%+.4f chi2=%5.2f [%s]\n",
                name, mean, sd, kurt, p_gt, corr, chi2, ok ? "PASS" : "FAIL");
    return ok;
}

template <typename Fn0, typename Fn1>
static void bench_pair(const char* title, int B, int T, int iters, int trials,
                       unsigned long long* d_em,
                       const char* name0, Fn0 fn0,
                       const char* name1, Fn1 fn1) {
    int total_t = B * T;
    std::vector<unsigned long long> h_em(total_t);

    // Warmup & get exact emitted counts
    fn0(); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_em.data(), d_em, total_t * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    double n0 = 0; for (auto v : h_em) n0 += (double)v;

    fn1(); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_em.data(), d_em, total_t * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    double n1 = 0; for (auto v : h_em) n1 += (double)v;

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    std::vector<double> t0, t1;
    for (int tr = 0; tr < trials; ++tr) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventRecord(ev0)); fn0(); CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        t0.push_back((ms * 1e6) / n0);

        CUDA_CHECK(cudaEventRecord(ev0)); fn1(); CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        t1.push_back((ms * 1e6) / n1);
    }
    std::sort(t0.begin(), t0.end());
    std::sort(t1.begin(), t1.end());
    double m0 = t0[trials / 2], m1 = t1[trials / 2];
    double ratio = m0 / m1;
    std::printf("\n--- %s (N=%.2e/trial, median [min, max] of %d interleaved trials) ---\n",
                title, n0, trials);
    std::printf("  %-26s %8.5f [%8.5f, %8.5f] ns/sample  (1.000x)\n", name0, m0, t0.front(), t0.back());
    std::printf("  %-26s %8.5f [%8.5f, %8.5f] ns/sample  (%.3fx%s)\n",
                name1, m1, t1.front(), t1.back(), ratio, ratio > 1.0 ? " FASTER THAN BOX-MULLER!" : "");
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

int main() {
    const int T = 256, B = 24 * 8; // 49,152 threads
    const int TT = B * T;
    const int VAL_ITERS = 24;      // ~2.36M samples
    const int FP32_ITERS = 200000; // ~1.97e10 (20B) samples/trial
    const int FP64_ITERS = 20000;  // ~1.97e9 (2B) samples/trial (FP64 is 30x slower)
    const int TRIALS = 15;

    float  *d_val = nullptr, *d_ckf = nullptr;
    double *d_ckd = nullptr;
    unsigned long long *d_em = nullptr;
    CUDA_CHECK(cudaMalloc(&d_val, (size_t)TT * VAL_ITERS * 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ckf, (size_t)TT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ckd, (size_t)TT * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_em,  (size_t)TT * sizeof(unsigned long long)));

    // 1. Validate all new branch-free kernels
    std::printf("=== 2D Validation (N ~ 2.3M samples) ===\n");
    std::vector<float> h_val((size_t)TT * VAL_ITERS * 2);
    std::vector<unsigned long long> h_em(TT);
    bool ok = true;

    auto do_val = [&](const char* nm, auto launch) {
        launch(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_val.data(), d_val, h_val.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_em.data(), d_em, TT * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        ok &= validate_buf(nm, h_val, h_em, VAL_ITERS);
    };
    do_val("bm_bitpack (Taus)",      [&]{ kernel_bm_bitpack<TausPRNG, true><<<B, T>>>(d_val, VAL_ITERS, d_ckf, d_em); });
    do_val("zg8_branchfree (Taus)",  [&]{ kernel_zg8_branchfree<TausPRNG, true><<<B, T>>>(d_val, VAL_ITERS, d_ckf, d_em); });
    do_val("bm_bitpack (Xoshiro)",   [&]{ kernel_bm_bitpack<Xoshiro128PP, true><<<B, T>>>(d_val, VAL_ITERS, d_ckf, d_em); });
    do_val("zg8_branchfree (Xoshiro)",[&]{ kernel_zg8_branchfree<Xoshiro128PP, true><<<B, T>>>(d_val, VAL_ITERS, d_ckf, d_em); });
    do_val("bm_fp64 (Xoshiro)",      [&]{ kernel_bm_fp64<Xoshiro128PP, true><<<B, T>>>(d_val, VAL_ITERS, d_ckd, d_em); });
    do_val("zg8_bf_fp64 (Xoshiro)",  [&]{ kernel_zg8_branchfree_fp64<Xoshiro128PP, true><<<B, T>>>(d_val, VAL_ITERS, d_ckd, d_em); });
    if (!ok) { std::fprintf(stderr, "VALIDATION FAILED!\n"); return 1; }

    // 2. Benchmark 1: FP32 with Hybrid Tausworthe (20B/trial x 15 = 300B)
    bench_pair("FP32 + Hybrid Tausworthe", B, T, FP32_ITERS, TRIALS, d_em,
        "bm_bitpack (Taus)",     [&]{ kernel_bm_bitpack<TausPRNG, false><<<B, T>>>(d_val, FP32_ITERS, d_ckf, d_em); },
        "zg8_branchfree (Taus)", [&]{ kernel_zg8_branchfree<TausPRNG, false><<<B, T>>>(d_val, FP32_ITERS, d_ckf, d_em); });

    // 3. Benchmark 2: FP32 with Xoshiro128++ (20B/trial x 15 = 300B)
    bench_pair("FP32 + Xoshiro128++", B, T, FP32_ITERS, TRIALS, d_em,
        "bm_bitpack (Xoshiro)",     [&]{ kernel_bm_bitpack<Xoshiro128PP, false><<<B, T>>>(d_val, FP32_ITERS, d_ckf, d_em); },
        "zg8_branchfree (Xoshiro)", [&]{ kernel_zg8_branchfree<Xoshiro128PP, false><<<B, T>>>(d_val, FP32_ITERS, d_ckf, d_em); });

    // 4. Benchmark 3: FP64 (double) with Xoshiro128++ (2B/trial x 15 = 30B)
    bench_pair("FP64 (double) + Xoshiro128++", B, T, FP64_ITERS, TRIALS, d_em,
        "bm_fp64 (Xoshiro)",     [&]{ kernel_bm_fp64<Xoshiro128PP, false><<<B, T>>>(d_val, FP64_ITERS, d_ckd, d_em); },
        "zg8_bf_fp64 (Xoshiro)", [&]{ kernel_zg8_branchfree_fp64<Xoshiro128PP, false><<<B, T>>>(d_val, FP64_ITERS, d_ckd, d_em); });

    CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_ckf));
    CUDA_CHECK(cudaFree(d_ckd));
    CUDA_CHECK(cudaFree(d_em));
    return 0;
}
