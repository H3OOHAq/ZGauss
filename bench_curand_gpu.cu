// bench_curand_gpu.cu
// Apples-to-apples GPU benchmark comparing NVIDIA cuRAND (XORWOW & Philox4x32-10)
// against branch-free / asynchronous ZGauss8 and bit-packed Box-Muller:
//   Part 1: Standalone FP32 and FP64 arithmetic microbenchmark (checksum-only)
//   Part 2: End-to-end FP64 Overdamped Langevin Double-Well / Kramers Escape
//
// Build (IEEE-754 standard):
//   nvcc -O3 -arch=sm_89 bench_curand_gpu.cu -lcurand -o bench_curand_gpu.exe

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
        fprintf(stderr, "CUDA error %s:%d: %s\n",                            \
                __FILE__, __LINE__, cudaGetErrorString(_e));                 \
        exit(1);                                                             \
    }                                                                        \
} while (0)

// ---------------------------------------------------------------------------
// Xoshiro128++ (lightweight inline PRNG)
// ---------------------------------------------------------------------------
struct Xoshiro128pp {
    uint32_t s0, s1, s2, s3;
};

__device__ __forceinline__ uint32_t rotl32(uint32_t x, int k) {
    return (x << k) | (x >> (32 - k));
}

__device__ __forceinline__ uint64_t splitmix64_d(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ Xoshiro128pp xosh_init(uint64_t seed, uint64_t tid) {
    uint64_t x = seed ^ (tid * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL);
    uint64_t a = splitmix64_d(x);
    uint64_t b = splitmix64_d(x);
    Xoshiro128pp st;
    st.s0 = (uint32_t)a; st.s1 = (uint32_t)(a >> 32);
    st.s2 = (uint32_t)b; st.s3 = (uint32_t)(b >> 32);
    if ((st.s0 | st.s1 | st.s2 | st.s3) == 0u) st.s0 = 1u;
    return st;
}

__device__ __forceinline__ uint32_t xosh_next(Xoshiro128pp& st) {
    const uint32_t result = rotl32(st.s0 + st.s3, 7) + st.s0;
    const uint32_t t = st.s1 << 9;
    st.s2 ^= st.s0; st.s3 ^= st.s1; st.s1 ^= st.s2; st.s0 ^= st.s3;
    st.s2 ^= t; st.s3 = rotl32(st.s3, 11);
    return result;
}

// ---------------------------------------------------------------------------
// IEEE-754 bit-packing helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bits_to_f12(uint32_t r) {
    return __uint_as_float(0x3f800000u | (r & 0x007fffffu)); // [1, 2)
}

__device__ __forceinline__ double bits_to_d12(uint32_t hi, uint32_t lo) {
    uint64_t m = ((uint64_t)(hi & 0x000fffffu) << 32) | (uint64_t)lo;
    return __longlong_as_double((long long)(0x3ff0000000000000ULL | m)); // [1, 2)
}

// ---------------------------------------------------------------------------
// Pre-init kernels for cuRAND states (excluded from timed section)
// ---------------------------------------------------------------------------
__global__ void init_xorwow_k(curandStateXORWOW_t* states, uint64_t seed, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) curand_init(seed, (unsigned long long)tid, 0ULL, &states[tid]);
}

__global__ void init_philox_k(curandStatePhilox4_32_10_t* states, uint64_t seed, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) curand_init(seed, (unsigned long long)tid, 0ULL, &states[tid]);
}

// ---------------------------------------------------------------------------
// PART 1: Standalone Arithmetic Microbenchmark (Checksum-only)
// ---------------------------------------------------------------------------
constexpr double D_INV_SQRT2 = 0.70710678118654752440;
constexpr double D_OCT_LIM   = 0.85355339059327376220;
constexpr double D_LN_R2     = 0.15834718382037496177;
constexpr double D_TWO_PI    = 6.28318530717958647692;

constexpr float  F_INV_SQRT2 = 0.7071067811865475f;
constexpr float  F_OCT_LIM   = 0.8535533905932737f;
constexpr float  F_LN_R2     = 0.15834718382037496f;
constexpr float  F_TWO_PI    = 6.2831853071795865f;

// --- FP32 kernels (n_pairs pairs per thread) ---
__global__ void micro_fp32_curand_xorwow(curandStateXORWOW_t* states, int n_pairs, float* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    curandStateXORWOW_t st = states[tid];
    float acc = 0.0f;
    for (int i = 0; i < n_pairs; ++i) {
        float2 z = curand_normal2(&st);
        acc += z.x + z.y;
    }
    states[tid] = st;
    out[tid] = acc;
}

__global__ void micro_fp32_curand_philox(curandStatePhilox4_32_10_t* states, int n_pairs, float* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    curandStatePhilox4_32_10_t st = states[tid];
    float acc = 0.0f;
    for (int i = 0; i < n_pairs; i += 2) {
        float4 z = curand_normal4(&st);
        acc += (z.x + z.y) + (z.z + z.w);
    }
    states[tid] = st;
    out[tid] = acc;
}

__global__ void micro_fp32_bm_xoshiro(uint64_t seed, int n_pairs, float* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    Xoshiro128pp st = xosh_init(seed, (uint64_t)tid);
    float acc = 0.0f;
    for (int i = 0; i < n_pairs; ++i) {
        float u1 = (bits_to_f12(xosh_next(st)) - 1.0f) + 1.1920929e-7f;
        float u2 = bits_to_f12(xosh_next(st)) - 1.0f;
        float r = sqrtf(-2.0f * logf(u1));
        float s, c;
        sincosf(F_TWO_PI * u2, &s, &c);
        acc += r * c + r * s;
    }
    out[tid] = acc;
}

__global__ void micro_fp32_zg8_xoshiro(uint64_t seed, int n_pairs, float* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    Xoshiro128pp st = xosh_init(seed, (uint64_t)tid);
    float acc = 0.0f;
    int iters = (int)((double)n_pairs / 0.948059448969);
    for (int i = 0; i < iters; ++i) {
        uint32_t r0 = xosh_next(st);
        uint32_t r1 = xosh_next(st);
        float u1 = bits_to_f12(r0);
        float v1 = bits_to_f12(r1);
        float sh = (u1 + v1 > 3.0f) ? 2.0f : 1.0f;
        float u = u1 - sh;
        float v = v1 - sh;
        float bv = v * F_INV_SQRT2;
        float a0 = u + bv;
        float s  = fmaf(a0, a0, bv * bv);
        bool ok  = (s < F_OCT_LIM) && (s > 0.0f);
        float safe_s = ok ? s : 0.5f;
        float sc = ok ? sqrtf(-2.0f * (logf(safe_s) + F_LN_R2) / safe_s) : 0.0f;
        float a = a0 * sc;
        float b = (r0 & 0x40000000u) ? -(bv * sc) : (bv * sc);
        float x = (r0 & 0x80000000u) ? a : b;
        float y = (r0 & 0x80000000u) ? b : a;
        acc += x + y;
    }
    out[tid] = acc;
}

// --- FP64 kernels (n_pairs pairs per thread) ---
__global__ void micro_fp64_curand_xorwow(curandStateXORWOW_t* states, int n_pairs, double* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    curandStateXORWOW_t st = states[tid];
    double acc = 0.0;
    for (int i = 0; i < n_pairs; ++i) {
        double2 z = curand_normal2_double(&st);
        acc += z.x + z.y;
    }
    states[tid] = st;
    out[tid] = acc;
}

__global__ void micro_fp64_curand_philox(curandStatePhilox4_32_10_t* states, int n_pairs, double* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    curandStatePhilox4_32_10_t st = states[tid];
    double acc = 0.0;
    for (int i = 0; i < n_pairs; ++i) {
        double2 z = curand_normal2_double(&st);
        acc += z.x + z.y;
    }
    states[tid] = st;
    out[tid] = acc;
}

__global__ void micro_fp64_zg8_philox(curandStatePhilox4_32_10_t* states, int n_pairs, double* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    curandStatePhilox4_32_10_t st = states[tid];
    double acc = 0.0;
    int iters = (int)((double)n_pairs / 0.948059448969);
    for (int i = 0; i < iters; ++i) {
        uint4 r = curand4(&st);
        double u1 = bits_to_d12(r.x, r.y);
        double v1 = bits_to_d12(r.z, r.w);
        double sh = (u1 + v1 > 3.0) ? 2.0 : 1.0;
        double u  = u1 - sh;
        double v  = v1 - sh;
        double bv = v * D_INV_SQRT2;
        double a0 = u + bv;
        double s  = fma(a0, a0, bv * bv);
        bool ok   = (s < D_OCT_LIM) && (s > 0.0);
        double safe_s = ok ? s : 0.5;
        double sc = ok ? sqrt(-2.0 * (log(safe_s) + D_LN_R2) / safe_s) : 0.0;
        double a  = a0 * sc;
        double b  = (r.x & 0x40000000u) ? -(bv * sc) : (bv * sc);
        double x  = (r.x & 0x80000000u) ? a : b;
        double y  = (r.x & 0x80000000u) ? b : a;
        acc += x + y;
    }
    states[tid] = st;
    out[tid] = acc;
}

__global__ void micro_fp64_bm_xoshiro(uint64_t seed, int n_pairs, double* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    Xoshiro128pp st = xosh_init(seed, (uint64_t)tid);
    double acc = 0.0;
    for (int i = 0; i < n_pairs; ++i) {
        uint32_t r0 = xosh_next(st), r1 = xosh_next(st);
        uint32_t r2 = xosh_next(st), r3 = xosh_next(st);
        double u1 = (bits_to_d12(r0, r1) - 1.0) + 1.1102230246251565e-16;
        double u2 = bits_to_d12(r2, r3) - 1.0;
        double r  = sqrt(-2.0 * log(u1));
        double s, c;
        sincos(D_TWO_PI * u2, &s, &c);
        acc += r * c + r * s;
    }
    out[tid] = acc;
}

__global__ void micro_fp64_zg8_xoshiro(uint64_t seed, int n_pairs, double* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    Xoshiro128pp st = xosh_init(seed, (uint64_t)tid);
    double acc = 0.0;
    int iters = (int)((double)n_pairs / 0.948059448969);
    for (int i = 0; i < iters; ++i) {
        uint32_t r0 = xosh_next(st), r1 = xosh_next(st);
        uint32_t r2 = xosh_next(st), r3 = xosh_next(st);
        double u1 = bits_to_d12(r0, r1);
        double v1 = bits_to_d12(r2, r3);
        double sh = (u1 + v1 > 3.0) ? 2.0 : 1.0;
        double u  = u1 - sh;
        double v  = v1 - sh;
        double bv = v * D_INV_SQRT2;
        double a0 = u + bv;
        double s  = fma(a0, a0, bv * bv);
        bool ok   = (s < D_OCT_LIM) && (s > 0.0);
        double safe_s = ok ? s : 0.5;
        double sc = ok ? sqrt(-2.0 * (log(safe_s) + D_LN_R2) / safe_s) : 0.0;
        double a  = a0 * sc;
        double b  = (r0 & 0x40000000u) ? -(bv * sc) : (bv * sc);
        double x  = (r0 & 0x80000000u) ? a : b;
        double y  = (r0 & 0x80000000u) ? b : a;
        acc += x + y;
    }
    out[tid] = acc;
}

// ---------------------------------------------------------------------------
// PART 2: End-to-End FP64 Overdamped Langevin Double-Well / Kramers Escape
// ---------------------------------------------------------------------------
struct ObsOut {
    double sum_x2;
    double sum_x4;
    double fpt_sum;
    uint32_t fpt_cnt;
};

__device__ __forceinline__ void step_pair(
    double& xa, double& xb,
    double za, double zb,
    int st, int eq_start,
    double dt, double sigma,
    int& fpt_a, int& fpt_b,
    double& sum_x2, double& sum_x4)
{
    double fa = xa * (1.0 - xa * xa);
    double fb = xb * (1.0 - xb * xb);
    xa = fma(fa, dt, fma(sigma, za, xa));
    xb = fma(fb, dt, fma(sigma, zb, xb));

    if (fpt_a == 0 && xa >= 1.0) fpt_a = st + 1;
    if (fpt_b == 0 && xb >= 1.0) fpt_b = st + 1;

    if (st >= eq_start) {
        double xa2 = xa * xa, xb2 = xb * xb;
        sum_x2 += xa2 + xb2;
        sum_x4 += xa2 * xa2 + xb2 * xb2;
    }
}

__device__ __forceinline__ void store_obs(
    ObsOut* out, int tid, double sum_x2, double sum_x4,
    int fpt_a, int fpt_b, double dt)
{
    ObsOut o;
    o.sum_x2 = sum_x2;
    o.sum_x4 = sum_x4;
    o.fpt_sum = ((fpt_a > 0) ? (fpt_a * dt) : 0.0)
              + ((fpt_b > 0) ? (fpt_b * dt) : 0.0);
    o.fpt_cnt = (uint32_t)(fpt_a > 0) + (uint32_t)(fpt_b > 0);
    out[tid] = o;
}

__global__ void lang_physics_only(int n_steps, int eq_start, double dt, double sigma, ObsOut* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    double xa = -1.0 + 1e-6 * (double)(tid & 255);
    double xb = -1.0 - 1e-6 * (double)(tid & 255);
    int fpt_a = 0, fpt_b = 0;
    double sum_x2 = 0.0, sum_x4 = 0.0;
    for (int st = 0; st < n_steps; ++st) {
        step_pair(xa, xb, 0.0, 0.0, st, eq_start, dt, sigma, fpt_a, fpt_b, sum_x2, sum_x4);
    }
    store_obs(out, tid, sum_x2, sum_x4, fpt_a, fpt_b, dt);
}

__global__ void lang_curand_xorwow(
    curandStateXORWOW_t* states, int n_steps, int eq_start, double dt, double sigma, ObsOut* out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    curandStateXORWOW_t st_rng = states[tid];
    double xa = -1.0, xb = -1.0;
    int fpt_a = 0, fpt_b = 0;
    double sum_x2 = 0.0, sum_x4 = 0.0;
    for (int st = 0; st < n_steps; ++st) {
        double2 z = curand_normal2_double(&st_rng);
        step_pair(xa, xb, z.x, z.y, st, eq_start, dt, sigma, fpt_a, fpt_b, sum_x2, sum_x4);
    }
    states[tid] = st_rng;
    store_obs(out, tid, sum_x2, sum_x4, fpt_a, fpt_b, dt);
}

__global__ void lang_curand_philox(
    curandStatePhilox4_32_10_t* states, int n_steps, int eq_start, double dt, double sigma, ObsOut* out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    curandStatePhilox4_32_10_t st_rng = states[tid];
    double xa = -1.0, xb = -1.0;
    int fpt_a = 0, fpt_b = 0;
    double sum_x2 = 0.0, sum_x4 = 0.0;
    for (int st = 0; st < n_steps; ++st) {
        double2 z = curand_normal2_double(&st_rng);
        step_pair(xa, xb, z.x, z.y, st, eq_start, dt, sigma, fpt_a, fpt_b, sum_x2, sum_x4);
    }
    states[tid] = st_rng;
    store_obs(out, tid, sum_x2, sum_x4, fpt_a, fpt_b, dt);
}

__global__ void lang_zg8_philox_async(
    curandStatePhilox4_32_10_t* states, int n_steps, int eq_start, double dt, double sigma, ObsOut* out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    curandStatePhilox4_32_10_t st_rng = states[tid];
    double xa = -1.0, xb = -1.0;
    int fpt_a = 0, fpt_b = 0;
    double sum_x2 = 0.0, sum_x4 = 0.0;
    int st = 0;
    while (st < n_steps) {
        uint4 r = curand4(&st_rng);
        double u1 = bits_to_d12(r.x, r.y);
        double v1 = bits_to_d12(r.z, r.w);
        double sh = (u1 + v1 > 3.0) ? 2.0 : 1.0;
        double u  = u1 - sh;
        double v  = v1 - sh;
        double bv = v * D_INV_SQRT2;
        double a0 = u + bv;
        double s  = fma(a0, a0, bv * bv);
        if (s < D_OCT_LIM && s > 0.0) {
            double sc = sqrt(-2.0 * (log(s) + D_LN_R2) / s);
            double a  = a0 * sc;
            double b  = (r.x & 0x40000000u) ? -(bv * sc) : (bv * sc);
            double za = (r.x & 0x80000000u) ? a : b;
            double zb = (r.x & 0x80000000u) ? b : a;
            step_pair(xa, xb, za, zb, st, eq_start, dt, sigma, fpt_a, fpt_b, sum_x2, sum_x4);
            ++st;
        }
    }
    states[tid] = st_rng;
    store_obs(out, tid, sum_x2, sum_x4, fpt_a, fpt_b, dt);
}

__global__ void lang_bm_xoshiro(
    uint64_t seed, int n_steps, int eq_start, double dt, double sigma, ObsOut* out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    Xoshiro128pp st_rng = xosh_init(seed, (uint64_t)tid);
    double xa = -1.0, xb = -1.0;
    int fpt_a = 0, fpt_b = 0;
    double sum_x2 = 0.0, sum_x4 = 0.0;
    for (int st = 0; st < n_steps; ++st) {
        uint32_t r0 = xosh_next(st_rng), r1 = xosh_next(st_rng);
        uint32_t r2 = xosh_next(st_rng), r3 = xosh_next(st_rng);
        double u1 = (bits_to_d12(r0, r1) - 1.0) + 1.1102230246251565e-16;
        double u2 = bits_to_d12(r2, r3) - 1.0;
        double r  = sqrt(-2.0 * log(u1));
        double sn, cs;
        sincos(D_TWO_PI * u2, &sn, &cs);
        step_pair(xa, xb, r * cs, r * sn, st, eq_start, dt, sigma, fpt_a, fpt_b, sum_x2, sum_x4);
    }
    store_obs(out, tid, sum_x2, sum_x4, fpt_a, fpt_b, dt);
}

__global__ void lang_zg8_xoshiro_async(
    uint64_t seed, int n_steps, int eq_start, double dt, double sigma, ObsOut* out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    Xoshiro128pp st_rng = xosh_init(seed, (uint64_t)tid);
    double xa = -1.0, xb = -1.0;
    int fpt_a = 0, fpt_b = 0;
    double sum_x2 = 0.0, sum_x4 = 0.0;
    int st = 0;
    while (st < n_steps) {
        uint32_t r0 = xosh_next(st_rng), r1 = xosh_next(st_rng);
        uint32_t r2 = xosh_next(st_rng), r3 = xosh_next(st_rng);
        double u1 = bits_to_d12(r0, r1);
        double v1 = bits_to_d12(r2, r3);
        double sh = (u1 + v1 > 3.0) ? 2.0 : 1.0;
        double u  = u1 - sh;
        double v  = v1 - sh;
        double bv = v * D_INV_SQRT2;
        double a0 = u + bv;
        double s  = fma(a0, a0, bv * bv);
        if (s < D_OCT_LIM && s > 0.0) {
            double sc = sqrt(-2.0 * (log(s) + D_LN_R2) / s);
            double a  = a0 * sc;
            double b  = (r0 & 0x40000000u) ? -(bv * sc) : (bv * sc);
            double za = (r0 & 0x80000000u) ? a : b;
            double zb = (r0 & 0x80000000u) ? b : a;
            step_pair(xa, xb, za, zb, st, eq_start, dt, sigma, fpt_a, fpt_b, sum_x2, sum_x4);
            ++st;
        }
    }
    store_obs(out, tid, sum_x2, sum_x4, fpt_a, fpt_b, dt);
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

template <typename Fn>
static double time_ms(Fn&& fn) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaEventRecord(a));
    fn();
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    return (double)ms;
}

int main() {
    const int BLOCKS  = 24 * 8; // 192 blocks
    const int THREADS = 256;
    const int NTHR    = BLOCKS * THREADS; // 49,152 threads

    curandStateXORWOW_t* d_xorwow = nullptr;
    curandStatePhilox4_32_10_t* d_philox = nullptr;
    float*  d_f = nullptr;
    double* d_d = nullptr;
    ObsOut* d_obs = nullptr;

    CUDA_CHECK(cudaMalloc(&d_xorwow, NTHR * sizeof(curandStateXORWOW_t)));
    CUDA_CHECK(cudaMalloc(&d_philox, NTHR * sizeof(curandStatePhilox4_32_10_t)));
    CUDA_CHECK(cudaMalloc(&d_f, NTHR * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d, NTHR * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_obs, NTHR * sizeof(ObsOut)));

    init_xorwow_k<<<BLOCKS, THREADS>>>(d_xorwow, 20260704ULL, NTHR);
    init_philox_k<<<BLOCKS, THREADS>>>(d_philox, 20260704ULL, NTHR);
    CUDA_CHECK(cudaDeviceSynchronize());

    // =======================================================================
    // PART 1A: FP32 Standalone Microbenchmark (checksum-only)
    // =======================================================================
    {
        const int PAIRS32 = 200000; // 49,152 * 200,000 * 2 = 1.966e10 normals/trial
        const double N32  = (double)NTHR * (double)PAIRS32 * 2.0;
        const int TRIALS  = 11;

        const char* names[4] = {
            "curand_xorwow_fp32",
            "curand_philox_fp32",
            "bm_xoshiro_fp32",
            "zg8_xoshiro_fp32"
        };
        std::vector<double> t[4];
        // Warmup
        micro_fp32_curand_philox<<<BLOCKS, THREADS>>>(d_philox, 1000, d_f);
        CUDA_CHECK(cudaDeviceSynchronize());

        for (int tr = 0; tr < TRIALS; ++tr) {
            uint64_t sd = 20260704ULL + tr * 131ULL;
            t[0].push_back(time_ms([&]{ micro_fp32_curand_xorwow<<<BLOCKS, THREADS>>>(d_xorwow, PAIRS32, d_f); }));
            t[1].push_back(time_ms([&]{ micro_fp32_curand_philox<<<BLOCKS, THREADS>>>(d_philox, PAIRS32, d_f); }));
            t[2].push_back(time_ms([&]{ micro_fp32_bm_xoshiro<<<BLOCKS, THREADS>>>(sd, PAIRS32, d_f); }));
            t[3].push_back(time_ms([&]{ micro_fp32_zg8_xoshiro<<<BLOCKS, THREADS>>>(sd, PAIRS32, d_f); }));
        }

        printf("=== PART 1A: FP32 Microbenchmark (checksum-only, N = %.2e/trial, %d trials) ===\n", N32, TRIALS);
        printf("%-24s %10s %22s %12s\n", "Kernel", "ns/sample", "[min, max]", "vs Philox");
        double base = (median_val(t[1]) * 1e6) / N32;
        for (int k = 0; k < 4; ++k) {
            double med = (median_val(t[k]) * 1e6) / N32;
            double mn  = (*std::min_element(t[k].begin(), t[k].end()) * 1e6) / N32;
            double mx  = (*std::max_element(t[k].begin(), t[k].end()) * 1e6) / N32;
            printf("%-24s %10.5f [%9.5f, %9.5f] %11.3fx\n", names[k], med, mn, mx, base / med);
        }
        printf("\n");
    }

    // =======================================================================
    // PART 1B: FP64 Standalone Microbenchmark (checksum-only)
    // =======================================================================
    {
        const int PAIRS64 = 20000; // 49,152 * 20,000 * 2 = 1.966e9 normals/trial
        const double N64  = (double)NTHR * (double)PAIRS64 * 2.0;
        const int TRIALS  = 11;

        const char* names[5] = {
            "curand_xorwow_fp64",
            "curand_philox_fp64",
            "zg8_philox_fp64",
            "bm_xoshiro_fp64",
            "zg8_xoshiro_fp64"
        };
        std::vector<double> t[5];
        for (int tr = 0; tr < TRIALS; ++tr) {
            uint64_t sd = 20260704ULL + tr * 131ULL;
            t[0].push_back(time_ms([&]{ micro_fp64_curand_xorwow<<<BLOCKS, THREADS>>>(d_xorwow, PAIRS64, d_d); }));
            t[1].push_back(time_ms([&]{ micro_fp64_curand_philox<<<BLOCKS, THREADS>>>(d_philox, PAIRS64, d_d); }));
            t[2].push_back(time_ms([&]{ micro_fp64_zg8_philox<<<BLOCKS, THREADS>>>(d_philox, PAIRS64, d_d); }));
            t[3].push_back(time_ms([&]{ micro_fp64_bm_xoshiro<<<BLOCKS, THREADS>>>(sd, PAIRS64, d_d); }));
            t[4].push_back(time_ms([&]{ micro_fp64_zg8_xoshiro<<<BLOCKS, THREADS>>>(sd, PAIRS64, d_d); }));
        }

        printf("=== PART 1B: FP64 Microbenchmark (checksum-only, N = %.2e/trial, %d trials) ===\n", N64, TRIALS);
        printf("%-24s %10s %22s %12s\n", "Kernel", "ns/sample", "[min, max]", "vs Philox");
        double base = (median_val(t[1]) * 1e6) / N64;
        for (int k = 0; k < 5; ++k) {
            double med = (median_val(t[k]) * 1e6) / N64;
            double mn  = (*std::min_element(t[k].begin(), t[k].end()) * 1e6) / N64;
            double mx  = (*std::max_element(t[k].begin(), t[k].end()) * 1e6) / N64;
            printf("%-24s %10.5f [%9.5f, %9.5f] %11.3fx\n", names[k], med, mn, mx, base / med);
        }
        printf("\n");
    }

    // =======================================================================
    // PART 2: End-to-End FP64 Overdamped Langevin Double-Well
    // =======================================================================
    {
        const int N_STEPS  = 50000;
        const int EQ_START = 25000;
        const double D     = 0.10;
        const double dt    = 0.002;
        const double sigma = std::sqrt(2.0 * D * dt);
        const int TRIALS   = 11;

        const char* names[6] = {
            "physics_only",
            "curand_xorwow_fp64",
            "curand_philox_fp64",
            "zg8_philox_async_fp64",
            "bm_xoshiro_fp64",
            "zg8_xoshiro_async_fp64"
        };
        std::vector<double> t[6];
        std::vector<ObsOut> h_obs(NTHR);
        double obs_x2[6] = {}, obs_x4[6] = {}, obs_mfpt[6] = {};

        auto record_obs = [&](int k) {
            CUDA_CHECK(cudaMemcpy(h_obs.data(), d_obs, NTHR * sizeof(ObsOut), cudaMemcpyDeviceToHost));
            double sx2 = 0.0, sx4 = 0.0, sfpt = 0.0;
            uint64_t cnt = 0;
            for (int i = 0; i < NTHR; ++i) {
                sx2  += h_obs[i].sum_x2;
                sx4  += h_obs[i].sum_x4;
                sfpt += h_obs[i].fpt_sum;
                cnt  += h_obs[i].fpt_cnt;
            }
            double denom = 2.0 * (double)NTHR * (double)(N_STEPS - EQ_START);
            obs_x2[k]   = sx2 / denom;
            obs_x4[k]   = sx4 / denom;
            obs_mfpt[k] = (cnt > 0) ? (sfpt / (double)cnt) : 0.0;
        };

        for (int tr = 0; tr < TRIALS; ++tr) {
            uint64_t sd = 20260704ULL + tr * 131ULL;
            t[0].push_back(time_ms([&]{ lang_physics_only<<<BLOCKS, THREADS>>>(N_STEPS, EQ_START, dt, sigma, d_obs); }));
            t[1].push_back(time_ms([&]{ lang_curand_xorwow<<<BLOCKS, THREADS>>>(d_xorwow, N_STEPS, EQ_START, dt, sigma, d_obs); }));
            if (tr == 0) record_obs(1);
            t[2].push_back(time_ms([&]{ lang_curand_philox<<<BLOCKS, THREADS>>>(d_philox, N_STEPS, EQ_START, dt, sigma, d_obs); }));
            if (tr == 0) record_obs(2);
            t[3].push_back(time_ms([&]{ lang_zg8_philox_async<<<BLOCKS, THREADS>>>(d_philox, N_STEPS, EQ_START, dt, sigma, d_obs); }));
            if (tr == 0) record_obs(3);
            t[4].push_back(time_ms([&]{ lang_bm_xoshiro<<<BLOCKS, THREADS>>>(sd, N_STEPS, EQ_START, dt, sigma, d_obs); }));
            if (tr == 0) record_obs(4);
            t[5].push_back(time_ms([&]{ lang_zg8_xoshiro_async<<<BLOCKS, THREADS>>>(sd, N_STEPS, EQ_START, dt, sigma, d_obs); }));
            if (tr == 0) record_obs(5);
        }

        printf("=== PART 2: FP64 Overdamped Langevin Double-Well (98,304 traj x 50,000 steps = 4.92e9 normals/trial) ===\n");
        printf("Exact Boltzmann (D=0.10): <x^2> = 0.87136, <x^4> = 0.97136\n");
        printf("%-24s %8s %18s %9s %9s %8s %8s %8s\n",
               "Kernel", "wall ms", "[min, max]", "RNG share", "vs Philox", "<x^2>", "<x^4>", "MFPT");
        double t_phys = median_val(t[0]);
        double t_phil = median_val(t[2]);
        for (int k = 0; k < 6; ++k) {
            double med = median_val(t[k]);
            double mn  = *std::min_element(t[k].begin(), t[k].end());
            double mx  = *std::max_element(t[k].begin(), t[k].end());
            if (k == 0) {
                printf("%-24s %8.1f [%7.1f, %7.1f] %9s %9s %8s %8s %8s\n",
                       names[k], med, mn, mx, "---", "---", "---", "---", "---");
            } else {
                double share = 100.0 * (med - t_phys) / med;
                printf("%-24s %8.1f [%7.1f, %7.1f] %8.1f%% %8.3fx %8.5f %8.5f %8.3f\n",
                       names[k], med, mn, mx, share, t_phil / med, obs_x2[k], obs_x4[k], obs_mfpt[k]);
            }
        }
    }

    CUDA_CHECK(cudaFree(d_xorwow));
    CUDA_CHECK(cudaFree(d_philox));
    CUDA_CHECK(cudaFree(d_f));
    CUDA_CHECK(cudaFree(d_d));
    CUDA_CHECK(cudaFree(d_obs));
    return 0;
}
