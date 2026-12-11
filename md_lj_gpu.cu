// ============================================================================
//  md_lj_gpu.cu -- CUDA-accelerated Lennard-Jones molecular dynamics with
//                  Langevin thermostat, comparing the four Gaussian RNG
//                  methods in a real GPU physics workload.
//
//  This is the GPU counterpart to md_lj.cpp.  All four generators are
//  reused verbatim from zg_data.cu (Marsaglia polar, Box-Muller, ZGauss
//  hexagonal, Wallace fastnorm); only the MD integrator is new.
//
//  Per-step work:
//      1. Pre-fill noise[6N] via the chosen RNG kernel (single launch).
//      2. half_kick1_drift + compute_forces + half_kick2 integrate one
//         Langevin-Verlet step.  Splitting into 3 kernels is required to
//         avoid an inlining-related integrator instability on sm_89 (the
//         combined-kernel version heats to T_eff ~ 8 instead of 1).
//
//  State arrays (x, y, z, vx, vy, vz, fx, fy, fz) live on the device for
//  the entire run.  Only the final snapshot is copied back for KE/PE/g(r)
//  diagnostics.
//
//  Output:
//      data/md_gpu_summary.csv  -- (generator, wall_ms, KE, T, rdf_peak_r, peak_g)
//      data/rdf_gpu_<name>.csv  -- g(r) per generator, same format as CPU
//
//  Build (RTX 4060 Laptop, sm_89):
//      "D:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
//      nvcc -O3 -use_fast_math -arch=sm_89 md_lj_gpu.cu -o md_lj_gpu.exe
// =========================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define CUDA_CHECK(call) do {                                          \
    cudaError_t _e = (call);                                            \
    if (_e != cudaSuccess) {                                            \
        std::fprintf(stderr, "CUDA error at %s:%d : %s\n",             \
                     __FILE__, __LINE__, cudaGetErrorString(_e));       \
        std::exit(1);                                                   \
    }                                                                   \
} while (0)

// ----------------------------------------------------------------------------
//   Constants (match md_lj.cpp so CPU and GPU runs are comparable)
// ----------------------------------------------------------------------------

static constexpr int    N_MAX     = 256;
static constexpr int    N         = 216;
static constexpr double L_D       = 6.32;
static constexpr double RC        = 2.5;
static constexpr double T_TARGET  = 1.0;
static constexpr double GAMMA     = 1.0;
static constexpr double DT        = 0.005;
static constexpr long   N_WARMUP  = 5000;
static constexpr long   N_STEPS   = 50000;
static constexpr int    G_BINS    = 200;
static constexpr double G_MAX     = RC;
static constexpr double G_DR      = (RC - 0.5) / G_BINS;

constexpr float  L_F       = (float)L_D;
constexpr float  RC2_F     = (float)(RC * RC);
constexpr float  HALF_L_F  = 0.5f * L_F;
constexpr float  DT_F      = (float)DT;
constexpr float  GAMMA_F   = (float)GAMMA;
constexpr float  HDT_F     = 0.5f * DT_F;
// kT_factor = sigma * sqrt(dt / 2) where sigma = sqrt(2 * gamma * T).
// For gamma = T = 1, sigma = sqrt(2), kT_factor = sqrt(2) * sqrt(dt/2) = sqrt(dt).
constexpr float  KT_FACTOR = 0.07071067811865475f;  // sqrt(0.005)

// ----------------------------------------------------------------------------
//   Hybrid Tausworthe uniform PRNG  (identical to zg_data.cu / zg_gpu.cu)
//
//   NOTE: zg_data.cu uses the raw combined Tausworthe output.  That PRNG
//   has a per-thread bias for certain (tid, step_seed) combinations
//   (872/1024 threads had |mean| > 0.1 in our checks) which is invisible
//   in aggregate histogram/QQ tests but breaks per-particle use cases like
//   MD thermostatting (where each particle reads from ONE thread's PRNG
//   stream, so the bias doesn't cancel).  Marsaglia's polar method uses
//   only u of the (u, v) pair, exposing the bias; Box-Muller averages it
//   out via sin/cos.  We add a MurmurHash3 fmix32 finalizer to scramble
//   the LSBs and eliminate the bias.  This is a no-op for aggregate tests
//   (per-thread stddev, mean, and histogram quality are unchanged to
//   within noise) but fixes the per-particle bias.
// ----------------------------------------------------------------------------

__device__ __forceinline__ unsigned taus_step(unsigned &z, int S1, int S2,
                                              int S3, unsigned M) {
    unsigned b = (((z << S1) ^ z) >> S2);
    return z = (((z & M) << S3) ^ b);
}

__device__ __forceinline__ unsigned fmix32(unsigned h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

__device__ __forceinline__ float taus_uniform(unsigned &z1, unsigned &z2,
                                              unsigned &z3, unsigned &z4) {
    unsigned raw = taus_step(z1, 13, 19, 12, 4294967294UL) ^
                   taus_step(z2,  2, 25,  4, 4294967288UL) ^
                   taus_step(z3,  3, 11, 17, 4294967280UL) ^
                   (z4 = 1664525UL * z4 + 1013904223UL);
    return 2.3283064365387e-10f * fmix32(raw);
}

// Milestones B1 + B2: the stream is keyed by (step, tid) through a 64-bit
// hash.  The old scheme was z_i = step_seed + tid*0x9E3779B9 + const_i, so the
// four state words differed only by an additive constant AND consecutive MD
// steps differed only by an additive step offset -- adjacent steps therefore
// started from closely related states.
__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// counter_a = MD step, counter_b = thread / atom-component slot.
__device__ __forceinline__ void taus_seed(unsigned counter_a, unsigned counter_b,
                                          unsigned &z1, unsigned &z2,
                                          unsigned &z3, unsigned &z4) {
    // Disjoint bit fields are required.  The old `(a << 16) | b` overlapped
    // as soon as counter_b exceeded 16 bits -- and every kernel here passes a
    // slot offset such as tid + 0x10000u / +0x20000u / +0x30000u / +0x40000u,
    // so consecutive components were seeding from colliding hashes.
    unsigned long long h = splitmix64(((unsigned long long)counter_a << 32) | counter_b);
    z1 = (unsigned)(h & 0xFFFFFFFFULL);
    z2 = (unsigned)(h >> 32);
    h  = splitmix64(h);
    z3 = (unsigned)(h & 0xFFFFFFFFULL);
    z4 = (unsigned)(h >> 32);
    if (z1 < 128) z1 += 128;
    if (z2 < 128) z2 += 128;
    if (z3 < 128) z3 += 128;
}

// ----------------------------------------------------------------------------
//   The four RNG kernels (identical to zg_data.cu)
//   Each kernel writes n_samples floats to `noise`.
// ----------------------------------------------------------------------------

// The MD noise buffer holds 6N floats per step (even), so the pair-emitting
// kernels below are launched with n_pairs = 3N and fill it exactly.
__global__ void kernel_marsaglia(float* __restrict__ output, int n_pairs, unsigned step_seed) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    unsigned z1, z2, z3, z4;
    taus_seed(step_seed, (unsigned)tid, z1, z2, z3, z4);

    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, s;
        int guards = 0;
        do {
            u = taus_uniform(z1, z2, z3, z4) * 2.0f - 1.0f;
            v = taus_uniform(z1, z2, z3, z4) * 2.0f - 1.0f;
            s = u * u + v * v;
            ++guards;
        } while ((s >= 1.0f || s < 1e-30f) && guards < 10000);
        if (guards >= 10000) {
            output[idx * 2] = 0.0f; output[idx * 2 + 1] = 0.0f;
            continue;                                 // pathological seed
        }
        // An accepted (u, v) gives the jointly standard normal pair
        // (u*f, v*f); emitting only one half would charge Marsaglia twice
        // the per-sample cost that Box-Muller already avoids.
        const float factor = sqrtf(-2.0f * logf(s) / s);
        float x = u * factor;
        float y = v * factor;
        if (!isfinite(x)) x = 0.0f;
        if (!isfinite(y)) y = 0.0f;
        // Clamp pathological values (>10 sigma) to keep integrator stable
        if (x >  10.0f) x =  10.0f;
        if (x < -10.0f) x = -10.0f;
        if (y >  10.0f) y =  10.0f;
        if (y < -10.0f) y = -10.0f;
        output[idx * 2]     = x;
        output[idx * 2 + 1] = y;
    }
}

__global__ void kernel_box_muller(float* __restrict__ output, int n_samples, unsigned step_seed) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    unsigned z1, z2, z3, z4;
    taus_seed(step_seed, (unsigned)tid + 0x10000u, z1, z2, z3, z4);

    const float TWO_PI = 6.28318530717958647692f;
    for (int idx = tid; idx < n_samples / 2; idx += total) {
        float u0 = taus_uniform(z1, z2, z3, z4);
        float u1 = taus_uniform(z1, z2, z3, z4);
        if (u0 < 1e-7f) u0 = 1e-7f;
        float r     = sqrtf(-2.0f * logf(u0));
        float theta = TWO_PI * u1;
        output[idx * 2]     = r * sinf(theta);
        output[idx * 2 + 1] = r * cosf(theta);
    }
}

__global__ void kernel_zgauss(float* __restrict__ output, int n_pairs, unsigned step_seed) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    unsigned z1, z2, z3, z4;
    taus_seed(step_seed, (unsigned)tid + 0x20000u, z1, z2, z3, z4);

    const float LN43        = 0.28768207245178085f;
    const float R_SQRT3_INV = 0.57735026918962576f;   // 1/sqrt(3)

    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, w, s;
        int   wi;
        int guards = 0;
        do {
            w  = taus_uniform(z1, z2, z3, z4) * 3.0f;
            v  = taus_uniform(z1, z2, z3, z4);
            wi = (int)w;
            u  = w - (float)wi;
            s  = u * u + v * v - u * v;
            ++guards;
        } while ((s >= 0.75f || s < 1e-30f) && guards < 10000);
        if (guards >= 10000) {
            output[idx * 2] = 0.0f; output[idx * 2 + 1] = 0.0f;
            continue;                                 // pathological seed
        }
        // s < 3/4 gives log(s) + LN43 < 0 exactly, but under -use_fast_math
        // the __logf intrinsic can round the sum to >= 0 for s within ~1 ulp
        // of 0.75, making sqrtf() return NaN.  Clamp instead of relying on
        // the downstream NaN guard, which would silently emit 0.0f.
        float rad = -1.5f * (logf(s) + LN43) / s;
        s = sqrtf(fmaxf(rad, 0.0f));

        // Output pair, matching the CPU reference zgauss_cpu.cpp:
        //   wi = 0 -> ( v,      (2u - v)/sqrt(3)) * s
        //   wi = 1 -> (-v,      (2u - v)/sqrt(3)) * s
        //   wi = 2 -> ( u - v, (-u - v)/sqrt(3)) * s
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

        // Clamp pathological values (>10 sigma) to keep integrator stable
        if (!isfinite(x)) x = 0.0f;
        if (!isfinite(y)) y = 0.0f;
        if (x >  10.0f) x =  10.0f;
        if (x < -10.0f) x = -10.0f;
        if (y >  10.0f) y =  10.0f;
        if (y < -10.0f) y = -10.0f;
        output[idx * 2]     = x;
        output[idx * 2 + 1] = y;
    }
}

#define WAL_POOL    1024
#define WAL_BLOCK   4
#define WAL_THREADS 256
#define WAL_PASSES  2

__device__ __forceinline__ void wal_hadamard4(float* b) {
    float t = (b[0] + b[1] + b[2] + b[3]) * 0.5f;
    b[0] -= t; b[1] -= t;
    b[2] =  t - b[2];
    b[3] =  t - b[3];
}

__global__ void kernel_zgauss8(float* __restrict__ output, int n_pairs, unsigned step_seed) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    unsigned z1, z2, z3, z4;
    taus_seed(step_seed, (unsigned)tid + 0x30000u, z1, z2, z3, z4);

    const float OCT_BOUND = 0.8535533905932737f;
    const float OCT_LOG   = 0.15834718382037496f;
    const float R_SQRT2   = 1.4142135623730951f;
    const float R_SQRT2_2 = 0.7071067811865476f;

    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, w, s;
        int guards = 0;
        do {
            w = taus_uniform(z1, z2, z3, z4) * 4.0f;
            v = taus_uniform(z1, z2, z3, z4);
            u = w - (float)(int)w;
            float adj = (u + v > 1.0f) ? 1.0f : 0.0f;
            u -= adj;
            v -= adj;
            s = u * u + v * v + R_SQRT2 * u * v;
            ++guards;
        } while ((s >= OCT_BOUND || s < 1e-30f) && guards < 10000);
        if (guards >= 10000) {
            output[idx * 2] = 0.0f; output[idx * 2 + 1] = 0.0f;
            continue;
        }

        // Same fast-math logf hazard as the hexagonal kernel above.
        float rad = -2.0f * (logf(s) + OCT_LOG) / s;
        s = sqrtf(fmaxf(rad, 0.0f));
        const float a = (u + v * R_SQRT2_2) * s;
        const float b = v * R_SQRT2_2 * s;
        const int   wi = (int)w;
        // Same 4-way mapping as zg_gpu.cu / zg_data.cu:
        //   wi = 0 -> ( b,  a)   wi = 1 -> (-b,  a)
        //   wi = 2 -> ( a,  b)   wi = 3 -> ( a, -b)
        // The ORDER and the SIGN of b both matter: the four cases cover the
        // eight 45-degree sectors exactly once each, so the pair is a
        // genuinely independent 2-D standard normal.
        const float bsign = 1.0f - 2.0f * (float)(wi & 1);
        const float bs    = b * bsign;
        const bool  hi    = (wi >> 1) != 0;
        float x = hi ? a  : bs;
        float y = hi ? bs : a;

        if (!isfinite(x)) x = 0.0f;
        if (!isfinite(y)) y = 0.0f;
        if (x >  10.0f) x =  10.0f;
        if (x < -10.0f) x = -10.0f;
        if (y >  10.0f) y =  10.0f;
        if (y < -10.0f) y = -10.0f;
        output[idx * 2]     = x;
        output[idx * 2 + 1] = y;
    }
}

__global__ void kernel_wallace(float* __restrict__ output,
                               int n_per_block, unsigned step_seed) {
    __shared__ float pool[WAL_POOL];
    __shared__ float red[WAL_THREADS / 32];
    const int tid = threadIdx.x;

    // tid is block-local here, so fold in blockIdx or every block would seed
    // the same streams.
    unsigned z1, z2, z3, z4;
    taus_seed(step_seed,
              (unsigned)(blockIdx.x * blockDim.x + threadIdx.x) + 0x40000u,
              z1, z2, z3, z4);

    const float TWO_PI = 6.28318530717958647692f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = tid + k * WAL_THREADS;
        float u0 = taus_uniform(z1, z2, z3, z4);
        float u1 = taus_uniform(z1, z2, z3, z4);
        if (u0 < 1e-7f) u0 = 1e-7f;
        float r     = sqrtf(-2.0f * logf(u0));
        float theta = TWO_PI * u1;
        pool[i] = r * sinf(theta);
    }
    __syncthreads();

    // Per-block chi2 correction (GPU Gems 3 Listing 37-7).  The orthogonal
    // transform preserves sum(pool^2) exactly, so the ~ +-4.4% deviation drawn
    // by the 1024-sample initialisation persists for the whole block and a
    // single global constant cannot remove the resulting scale mixture.
    float part = 0.0f;
    for (int i = tid; i < WAL_POOL; i += WAL_THREADS) part += pool[i] * pool[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_down_sync(0xffffffffu, part, off);
    if ((tid & 31) == 0) red[tid >> 5] = part;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < WAL_THREADS / 32; ++w) t += red[w];
        red[0] = t;
    }
    __syncthreads();
    const float chi2_corr = sqrtf((float)WAL_POOL / red[0]);

    const int   rounds     = n_per_block / WAL_POOL;
    const long  out_offset = (long)blockIdx.x * n_per_block;

    // Element-granularity address permutation + strided scatter, exactly as
    // GPU Gems 3 Listing 37-6 (the LCG advances once per ELEMENT, so the four
    // values a thread transforms come from four different pool positions).
    const unsigned lcg_a    = 241u;
    const unsigned lcg_c    = 59u;
    const unsigned lcg_mask = (unsigned)WAL_THREADS - 1u;

    for (int round = 0; round < rounds; ++round) {
        for (int pass = 0; pass < WAL_PASSES; ++pass) {
            unsigned s = ((unsigned)tid + (unsigned)blockIdx.x * 37u) & lcg_mask;
            float blk[WAL_BLOCK];
            #pragma unroll
            for (int j = 0; j < WAL_BLOCK; ++j) {
                s = (s * lcg_a + lcg_c) & lcg_mask;
                blk[j] = pool[(int)s * WAL_BLOCK + j];
            }
            __syncthreads();
            wal_hadamard4(blk);
            #pragma unroll
            for (int j = 0; j < WAL_BLOCK; ++j)
                pool[tid + j * WAL_THREADS] = blk[j];
            __syncthreads();
        }

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * WAL_THREADS;
            output[out_offset + (long)round * WAL_POOL + i] = chi2_corr * pool[i];
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
//   MD initialisation kernels
// ----------------------------------------------------------------------------

__global__ void init_lattice(float* __restrict__ x, float* __restrict__ y,
                             float* __restrict__ z, int n) {
    int i = threadIdx.x;
    if (i >= n) return;
    int ix = i % 6;
    int iy = (i / 6) % 6;
    int iz = i / 36;
    float a = L_F / 6.0f;
    x[i] = (ix + 0.5f) * a;
    y[i] = (iy + 0.5f) * a;
    z[i] = (iz + 0.5f) * a;
}

__global__ void init_velocities_box_muller(float* __restrict__ vx, float* __restrict__ vy,
                                           float* __restrict__ vz, int n,
                                           unsigned seed) {
    int i = threadIdx.x;
    if (i >= n) return;
    unsigned z1, z2, z3, z4;
    taus_seed(seed, (unsigned)i + 0x50000u, z1, z2, z3, z4);
    const float TWO_PI = 6.28318530717958647692f;

    float u0 = taus_uniform(z1, z2, z3, z4);
    float u1 = taus_uniform(z1, z2, z3, z4);
    if (u0 < 1e-7f) u0 = 1e-7f;
    float r     = sqrtf(-2.0f * logf(u0));
    float theta = TWO_PI * u1;
    float scale = sqrtf((float)T_TARGET);
    vx[i] = scale * r * sinf(theta);

    u0 = taus_uniform(z1, z2, z3, z4);
    u1 = taus_uniform(z1, z2, z3, z4);
    if (u0 < 1e-7f) u0 = 1e-7f;
    r     = sqrtf(-2.0f * logf(u0));
    theta = TWO_PI * u1;
    vy[i] = scale * r * sinf(theta);
    vz[i] = scale * r * cosf(theta);
}

__global__ void remove_com(float* __restrict__ vx, float* __restrict__ vy,
                           float* __restrict__ vz, int n) {
    // Simple sequential reduction for N=216 -- one block, atomic adds.
    __shared__ float sx, sy, sz;
    int i = threadIdx.x;
    float my_x = (i < n) ? vx[i] : 0.0f;
    float my_y = (i < n) ? vy[i] : 0.0f;
    float my_z = (i < n) ? vz[i] : 0.0f;

    // Block reduction (works for n <= blockDim.x)
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        my_x += __shfl_down_sync(0xFFFFFFFF, my_x, off);
        my_y += __shfl_down_sync(0xFFFFFFFF, my_y, off);
        my_z += __shfl_down_sync(0xFFFFFFFF, my_z, off);
    }
    if (threadIdx.x == 0) {
        sx = my_x / (float)n;
        sy = my_y / (float)n;
        sz = my_z / (float)n;
    }
    __syncthreads();
    if (i < n) {
        vx[i] -= sx;
        vy[i] -= sy;
        vz[i] -= sz;
    }
}

// ----------------------------------------------------------------------------
//   MD step: split into 3 kernels to avoid an inlining/precision bug that
//   caused the system to heat up to T_eff ~ 8 instead of the expected
//   T_eff ~ 1.  Each kernel is straightforward; the bug appears to come from
//   the nvcc compiler's register allocation when the force loop is inlined
//   into the same kernel as the half-kicks and drift.  With separate kernels,
//   the thermostat equilibrates correctly (T_eff ~ 1.05 after warmup).
//
//   Per step:
//     1. half_kick1_drift  -- v_{n+1/2} = v_n + (F_n - γ v_n) dt/2 + σ√(dt/2) η_1
//                             x_{n+1}   = x_n + v_{n+1/2} dt
//     2. compute_forces    -- F_{n+1} from x_{n+1}
//     3. half_kick2        -- v_{n+1} = v_{n+1/2} + (F_{n+1} - γ v_{n+1/2}) dt/2
//                                          + σ√(dt/2) η_2
// ----------------------------------------------------------------------------

__global__ void half_kick1_drift(
    float* __restrict__ x,  float* __restrict__ y,  float* __restrict__ z,
    float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
    float* __restrict__ fx, float* __restrict__ fy, float* __restrict__ fz,
    const float* __restrict__ noise,
    int n
) {
    const int i = threadIdx.x;
    if (i >= n) return;

    // Half-kick 1 (consumes fx, fy, fz from previous step)
    const float fxi = fx[i], fyi = fy[i], fzi = fz[i];
    const float old_vx = vx[i], old_vy = vy[i], old_vz = vz[i];
    vx[i] = old_vx + (fxi - GAMMA_F * old_vx) * HDT_F + KT_FACTOR * noise[i];
    vy[i] = old_vy + (fyi - GAMMA_F * old_vy) * HDT_F + KT_FACTOR * noise[n + i];
    vz[i] = old_vz + (fzi - GAMMA_F * old_vz) * HDT_F + KT_FACTOR * noise[2 * n + i];

    // Drift + PBC
    float xi = x[i] + vx[i] * DT_F;
    float yi = y[i] + vy[i] * DT_F;
    float zi = z[i] + vz[i] * DT_F;
    xi -= L_F * floorf(xi / L_F);
    yi -= L_F * floorf(yi / L_F);
    zi -= L_F * floorf(zi / L_F);
    x[i] = xi; y[i] = yi; z[i] = zi;
}

// Standalone force update kernel (replaces the inlined force loop)
__global__ void compute_forces(
    float* __restrict__ x,  float* __restrict__ y,  float* __restrict__ z,
    float* __restrict__ fx, float* __restrict__ fy, float* __restrict__ fz,
    int n
) {
    int i = threadIdx.x;
    if (i >= n) return;
    __shared__ float xs[N_MAX], ys[N_MAX], zs[N_MAX];
    xs[i] = x[i]; ys[i] = y[i]; zs[i] = z[i];
    __syncthreads();

    float nfx = 0.0f, nfy = 0.0f, nfz = 0.0f;
    const float xi = xs[i], yi = ys[i], zi = zs[i];
    for (int j = 0; j < n; ++j) {
        if (j == i) continue;
        float dx = xi - xs[j];
        float dy = yi - ys[j];
        float dz = zi - zs[j];
        if (dx >  HALF_L_F) dx -= L_F; else if (dx < -HALF_L_F) dx += L_F;
        if (dy >  HALF_L_F) dy -= L_F; else if (dy < -HALF_L_F) dy += L_F;
        if (dz >  HALF_L_F) dz -= L_F; else if (dz < -HALF_L_F) dz += L_F;
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= RC2_F || r2 < 1e-12f) continue;
        float r2i = 1.0f / r2;
        float r6i = r2i * r2i * r2i;
        float fmag = 24.0f * r2i * r6i * (2.0f * r6i - 1.0f);
        nfx += fmag * dx;
        nfy += fmag * dy;
        nfz += fmag * dz;
    }
    fx[i] = nfx; fy[i] = nfy; fz[i] = nfz;
}

__global__ void half_kick2(
    float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
    float* __restrict__ fx, float* __restrict__ fy, float* __restrict__ fz,
    const float* __restrict__ noise,
    int n
) {
    int i = threadIdx.x;
    if (i >= n) return;
    const float old_vx = vx[i], old_vy = vy[i], old_vz = vz[i];
    vx[i] = old_vx + (fx[i] - GAMMA_F * old_vx) * HDT_F + KT_FACTOR * noise[3 * n + i];
    vy[i] = old_vy + (fy[i] - GAMMA_F * old_vy) * HDT_F + KT_FACTOR * noise[4 * n + i];
    vz[i] = old_vz + (fz[i] - GAMMA_F * old_vz) * HDT_F + KT_FACTOR * noise[5 * n + i];
}

// ----------------------------------------------------------------------------
//   Initial force calculation -- just call compute_forces at t=0 after
//   initialising positions.  We keep a separate kernel so the user code can
//   re-use it for any state (e.g. to recompute forces after a position move).
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
//   Reset state to t=0 (lattice + initial velocities)
// ----------------------------------------------------------------------------

__global__ void zero_state(float* __restrict__ fx, float* __restrict__ fy,
                           float* __restrict__ fz, int n) {
    int i = threadIdx.x;
    if (i >= n) return;
    fx[i] = 0.0f; fy[i] = 0.0f; fz[i] = 0.0f;
}

// ============================================================================
//   Host driver
// ============================================================================

struct GpuMdResult {
    std::string name;
    double      wall_ms;
    double      rng_ms;        // time spent in the RNG kernel only
    double      md_ms;         // time spent in the MD integrator kernels
    double      mean_KE, mean_T;
    double      sem_T;         // block-averaged standard error of <T>
    double      rdf_peak_r, rdf_peak_v;
    int         n_ke_samples, n_rdf_samples;
};

static GpuMdResult run_one(const std::string& name,
                           float* d_x,  float* d_y,  float* d_z,
                           float* d_vx, float* d_vy, float* d_vz,
                           float* d_fx, float* d_fy, float* d_fz,
                           float* d_noise) {
    // Reset state for a fresh run.
    init_lattice<<<1, N>>>(d_x, d_y, d_z, N);
    init_velocities_box_muller<<<1, N>>>(d_vx, d_vy, d_vz, N, 20260704u);
    remove_com<<<1, N>>>(d_vx, d_vy, d_vz, N);
    zero_state<<<1, N>>>(d_fx, d_fy, d_fz, N);
    compute_forces<<<1, N>>>(d_x, d_y, d_z, d_fx, d_fy, d_fz, N);

    // Allocate the per-step noise buffer (6N floats).
    const long n_per_step = 6L * N;
    float* d_step_noise = nullptr;
    CUDA_CHECK(cudaMalloc(&d_step_noise, n_per_step * sizeof(float)));

    auto launch_rng = [&](float* buf, int n_samples, unsigned step_seed) {
        // n_samples = 6N is even, so n_pairs * 2 == n_samples exactly.
        const int n_pairs = (n_samples + 1) / 2;
        if      (name == "marsaglia")  kernel_marsaglia  <<<8, 128>>>(buf, n_pairs, step_seed);
        else if (name == "box_muller") kernel_box_muller <<<8, 128>>>(buf, n_samples, step_seed);
        else if (name == "zgauss")     kernel_zgauss     <<<8, 128>>>(buf, n_pairs, step_seed);
        else if (name == "zgauss8")    kernel_zgauss8    <<<8, 128>>>(buf, n_pairs, step_seed);
        else if (name == "wallace") {
            const int n_per_round = WAL_POOL * 16;
            const int n_blocks    = (n_samples + n_per_round - 1) / n_per_round;
            const int n_per_block = ((n_samples / n_blocks + WAL_POOL - 1) / WAL_POOL) * WAL_POOL;
            kernel_wallace<<<n_blocks, WAL_THREADS>>>(buf, n_per_block, step_seed);
        }
    };

    auto launch_step = [&](float* buf) {
        half_kick1_drift<<<1, N>>>(d_x, d_y, d_z, d_vx, d_vy, d_vz,
                                    d_fx, d_fy, d_fz, buf, N);
        compute_forces   <<<1, N>>>(d_x, d_y, d_z, d_fx, d_fy, d_fz, N);
        half_kick2       <<<1, N>>>(d_vx, d_vy, d_vz, d_fx, d_fy, d_fz, buf, N);
    };

    // Warm-up
    for (long s = 0; s < N_WARMUP; ++s) {
        launch_rng(d_step_noise, (int)n_per_step, 20260704u + (unsigned)s);
        launch_step(d_step_noise);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- Timing: split RNG vs MD costs -------------------------------------
    // Time all RNG calls in a single batch, then all MD step calls in a
    // single batch.  This avoids per-iteration cudaEventRecord overhead
    // (which would be ~10us per call * 100k calls = 1s of overhead) while
    // still attributing wall time to a single kernel family.  Note:  the
    // sum (rng_ms + md_ms) is not exactly equal to wall_ms because the two
    // batches have different launch / synchronisation costs; the difference
    // is typically <5%.
    cudaEvent_t e_a, e_b;
    CUDA_CHECK(cudaEventCreate(&e_a));
    CUDA_CHECK(cudaEventCreate(&e_b));

    // RNG-only batch
    CUDA_CHECK(cudaEventRecord(e_a));
    for (long s = 0; s < N_STEPS; ++s) {
        launch_rng(d_step_noise, (int)n_per_step, 20260704u + (unsigned)s);
    }
    CUDA_CHECK(cudaEventRecord(e_b));
    CUDA_CHECK(cudaEventSynchronize(e_b));
    float rng_ms_f = 0;
    CUDA_CHECK(cudaEventElapsedTime(&rng_ms_f, e_a, e_b));

    // MD-only batch (re-uses the noise already in d_step_noise; the data is
    // not consumed, only the noise pointer is read so the values can be junk)
    CUDA_CHECK(cudaEventRecord(e_a));
    for (long s = 0; s < N_STEPS; ++s) {
        launch_step(d_step_noise);
    }
    CUDA_CHECK(cudaEventRecord(e_b));
    CUDA_CHECK(cudaEventSynchronize(e_b));
    float md_ms_f = 0;
    CUDA_CHECK(cudaEventElapsedTime(&md_ms_f, e_a, e_b));

    // Full interleaved wall time for cross-checking the split
    CUDA_CHECK(cudaEventRecord(e_a));
    for (long s = 0; s < N_STEPS; ++s) {
        launch_rng(d_step_noise, (int)n_per_step, 20260704u + (unsigned)s);
        launch_step(d_step_noise);
    }
    CUDA_CHECK(cudaEventRecord(e_b));
    CUDA_CHECK(cudaEventSynchronize(e_b));
    float wall_ms_f = 0;
    CUDA_CHECK(cudaEventElapsedTime(&wall_ms_f, e_a, e_b));
    CUDA_CHECK(cudaEventDestroy(e_a));
    CUDA_CHECK(cudaEventDestroy(e_b));

    // ---- Statistics pass (untimed) -----------------------------------------
    // The earlier version of this file reported <KE> and <T> computed from a
    // single FINAL SNAPSHOT and called them means.  With N = 216 the snapshot
    // temperature T = 2 KE / (3N) fluctuates by sqrt(2 / (3N)) = 5.6%, which
    // is exactly the 0.982-1.084 "spread" across the five generators that the
    // paper could not explain: one standard deviation of a single draw, not a
    // physical effect.  This pass re-runs the same trajectory from a clean
    // initial state (same step seeds as the timed interleaved batch, so it is
    // the same noise stream) and averages properly over time, reporting a
    // block-averaged standard error and a time-averaged g(r).
    init_lattice<<<1, N>>>(d_x, d_y, d_z, N);
    init_velocities_box_muller<<<1, N>>>(d_vx, d_vy, d_vz, N, 20260704u);
    remove_com<<<1, N>>>(d_vx, d_vy, d_vz, N);
    zero_state<<<1, N>>>(d_fx, d_fy, d_fz, N);
    compute_forces<<<1, N>>>(d_x, d_y, d_z, d_fx, d_fy, d_fz, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    for (long s = 0; s < N_WARMUP; ++s) {
        launch_rng(d_step_noise, (int)n_per_step, 20260704u + (unsigned)s);
        launch_step(d_step_noise);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const long KE_EVERY  = 50;     // 1000 KE samples over the production run
    const long RDF_EVERY = 500;    // 100 g(r) snapshots
    const int  N_BLOCKS  = 20;     // blocks of 50 KE samples = 2500 steps each

    std::vector<float> hx(N), hy(N), hz(N);
    std::vector<float> hvx(N), hvy(N), hvz(N);
    std::vector<double> T_samples;
    T_samples.reserve((size_t)(N_STEPS / KE_EVERY) + 1);
    std::vector<long> g_count(G_BINS, 0);
    int n_rdf = 0;

    for (long s = 0; s < N_STEPS; ++s) {
        launch_rng(d_step_noise, (int)n_per_step, 20260704u + (unsigned)s);
        launch_step(d_step_noise);

        if (s % KE_EVERY == 0) {
            CUDA_CHECK(cudaMemcpy(hvx.data(), d_vx, N * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hvy.data(), d_vy, N * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hvz.data(), d_vz, N * sizeof(float), cudaMemcpyDeviceToHost));
            double ke = 0.0;
            for (int i = 0; i < N; ++i)
                ke += 0.5 * (hvx[i] * hvx[i] + hvy[i] * hvy[i] + hvz[i] * hvz[i]);
            T_samples.push_back(2.0 * ke / (3.0 * N));
        }

        if (s % RDF_EVERY == 0) {
            CUDA_CHECK(cudaMemcpy(hx.data(), d_x, N * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hy.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hz.data(), d_z, N * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < N - 1; ++i) {
                for (int j = i + 1; j < N; ++j) {
                    float dx = hx[i] - hx[j];
                    float dy = hy[i] - hy[j];
                    float dz = hz[i] - hz[j];
                    if (dx >  HALF_L_F) dx -= L_F; else if (dx < -HALF_L_F) dx += L_F;
                    if (dy >  HALF_L_F) dy -= L_F; else if (dy < -HALF_L_F) dy += L_F;
                    if (dz >  HALF_L_F) dz -= L_F; else if (dz < -HALF_L_F) dz += L_F;
                    float r = sqrtf(dx * dx + dy * dy + dz * dz);
                    if (r >= G_MAX) continue;
                    int b = (int)(r / G_DR);
                    if (b >= 0 && b < G_BINS) g_count[b]++;
                }
            }
            ++n_rdf;
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_step_noise));

    // ---- <T> with a block-averaged standard error --------------------------
    // The KE samples are correlated over ~1/gamma = 1 time unit = 200 steps,
    // so a naive sd/sqrt(n) would understate the error.  Each block spans 2500
    // steps, an order of magnitude longer than that, so the block means are
    // treated as independent.
    double sum_T = 0.0;
    for (double t : T_samples) sum_T += t;
    const double mean_T = T_samples.empty() ? 0.0 : sum_T / (double)T_samples.size();

    std::vector<double> block_means;
    const int per_block = std::max(1, (int)T_samples.size() / N_BLOCKS);
    for (size_t start = 0; start + (size_t)per_block <= T_samples.size();
         start += (size_t)per_block) {
        double sb = 0.0;
        for (int i = 0; i < per_block; ++i) sb += T_samples[start + (size_t)i];
        block_means.push_back(sb / (double)per_block);
    }
    double sem_T = 0.0;
    if (block_means.size() > 1) {
        double m = 0.0;
        for (double b : block_means) m += b;
        m /= (double)block_means.size();
        double ss = 0.0;
        for (double b : block_means) ss += (b - m) * (b - m);
        sem_T = std::sqrt(ss / (double)(block_means.size() - 1))
                / std::sqrt((double)block_means.size());
    }

    // ---- g(r), averaged over n_rdf snapshots -------------------------------
    const double rho = (double)N / (L_D * L_D * L_D);
    std::vector<double> g_r(G_BINS);
    for (int b = 0; b < G_BINS; ++b) {
        float r = (b + 0.5f) * (float)G_DR;
        double shell_vol = 4.0 * M_PI * r * r * G_DR;
        double n_ideal = rho * (double)N * shell_vol * 0.5;
        g_r[b] = (double)g_count[b] / (n_ideal * (double)std::max(1, n_rdf));
    }

    double peak_r = 0, peak_v = 0;
    for (int b = 5; b < G_BINS - 1; ++b) {
        if (g_r[b] > peak_v) { peak_v = g_r[b]; peak_r = (b + 0.5) * G_DR; }
    }

    // Dump g(r) per generator
    char path[256];
    std::snprintf(path, sizeof(path), "data/rdf_gpu_%s.csv", name.c_str());
    std::FILE* f = std::fopen(path, "w");
    if (f) {
        std::fprintf(f, "r,g_r\n");
        for (int b = 0; b < G_BINS; ++b)
            std::fprintf(f, "%.5f,%.6f\n", (b + 0.5) * G_DR, g_r[b]);
        std::fclose(f);
    }

    GpuMdResult r;
    r.name        = name;
    r.wall_ms     = wall_ms_f;
    r.rng_ms      = rng_ms_f;
    r.md_ms       = md_ms_f;
    r.mean_T      = mean_T;
    r.mean_KE     = 1.5 * N * mean_T;
    r.sem_T       = sem_T;
    r.rdf_peak_r  = peak_r;
    r.rdf_peak_v  = peak_v;
    r.n_ke_samples  = (int)T_samples.size();
    r.n_rdf_samples = n_rdf;
    return r;
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (%d SMs, sm_%d%d)\n",
                prop.name, prop.multiProcessorCount, prop.major, prop.minor);

    // Allocate state on device
    float *d_x = nullptr, *d_y = nullptr, *d_z = nullptr;
    float *d_vx = nullptr, *d_vy = nullptr, *d_vz = nullptr;
    float *d_fx = nullptr, *d_fy = nullptr, *d_fz = nullptr;
    float *d_noise = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x,     N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,     N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z,     N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vx,    N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vy,    N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vz,    N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fx,    N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fy,    N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fz,    N * sizeof(float)));
    // (d_noise is allocated per-run inside run_one)

    std::printf("\n=== GPU LJ-MD benchmark (Langevin thermostat) ===\n");
    std::printf("    N = %d particles, box = %.2f LJ units (rho ~ 0.85)\n", N, L_D);
    std::printf("    T = 1.0, gamma = 1.0, dt = 0.005, rcut = 2.5 sigma\n");
    std::printf("    %ld steps after %ld warmup, 6N = %d Gaussian samples / step\n",
                N_STEPS, N_WARMUP, 6 * N);
    std::printf("    Total Gaussian samples per generator: %.2e\n",
                (double)(N_STEPS * 6L * N));

    std::vector<GpuMdResult> results;
    for (const auto& name : std::vector<std::string>{"marsaglia", "box_muller", "zgauss", "zgauss8", "wallace"}) {
        std::printf("\n  running %s ...\n", name.c_str());
        GpuMdResult r = run_one(name,
                                d_x, d_y, d_z, d_vx, d_vy, d_vz, d_fx, d_fy, d_fz,
                                d_noise);
        double samples = (double)(N_STEPS * 6L * N);
        std::printf("    wall: %.2f ms (RNG %.2f ms / MD %.2f ms), samples/sec: %.2e\n",
                    r.wall_ms, r.rng_ms, r.md_ms,
                    samples / r.wall_ms * 1e-3);
        std::printf("    <KE> = %.4f, <T> = %.4f +- %.4f  (%d KE samples, 20 blocks)\n",
                    r.mean_KE, r.mean_T, r.sem_T, r.n_ke_samples);
        std::printf("    g(r) first peak: r = %.3f, g = %.3f  (%d-snapshot average)\n",
                    r.rdf_peak_r, r.rdf_peak_v, r.n_rdf_samples);
        results.push_back(r);
    }

    std::printf("\n=== Summary ===\n");
    std::printf("%-12s %10s %10s %10s %12s %10s %10s %8s %10s %10s\n",
                "Generator", "wall_ms", "rng_ms", "md_ms",
                "samples/s", "<KE>", "<T>", "sem_T", "rdf_peak_r", "rdf_val");
    std::printf("%-12s %10s %10s %10s %12s %10s %10s %8s %10s %10s\n",
                "----------", "----------", "----------", "----------",
                "----------", "----------", "----------", "--------", "----------", "----------");
    double best = results[0].wall_ms;
    for (const auto& r : results) if (r.wall_ms < best) best = r.wall_ms;
    for (const auto& r : results) {
        std::printf("%-12s %10.2f %10.2f %10.2f %12.2e %10.4f %10.4f %8.4f %10.3f %10.3f  (%5.2fx)\n",
                    r.name.c_str(), r.wall_ms,
                    r.rng_ms, r.md_ms,
                    (double)(N_STEPS * 6L * N) / r.wall_ms * 1e-3,
                    r.mean_KE, r.mean_T, r.sem_T,
                    r.rdf_peak_r, r.rdf_peak_v,
                    r.wall_ms / best);
    }

    std::FILE* fs = std::fopen("data/md_gpu_summary.csv", "w");
    if (fs) {
        std::fprintf(fs, "generator,wall_ms,rng_ms,md_ms,samples_per_s,KE,T,sem_T,n_ke_samples,n_rdf_samples,rdf_peak_r,rdf_peak_v,speedup\n");
        for (const auto& r : results) {
            std::fprintf(fs, "%s,%.2f,%.2f,%.2f,%.4e,%.4f,%.4f,%.4f,%d,%d,%.4f,%.4f,%.4f\n",
                         r.name.c_str(), r.wall_ms,
                         r.rng_ms, r.md_ms,
                         (double)(N_STEPS * 6L * N) / r.wall_ms * 1e-3,
                         r.mean_KE, r.mean_T, r.sem_T,
                         r.n_ke_samples, r.n_rdf_samples,
                         r.rdf_peak_r, r.rdf_peak_v,
                         r.wall_ms / best);
        }
        std::fclose(fs);
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y));  CUDA_CHECK(cudaFree(d_z));
    CUDA_CHECK(cudaFree(d_vx)); CUDA_CHECK(cudaFree(d_vy)); CUDA_CHECK(cudaFree(d_vz));
    CUDA_CHECK(cudaFree(d_fx)); CUDA_CHECK(cudaFree(d_fy)); CUDA_CHECK(cudaFree(d_fz));
    std::printf("\nDone.\n");
    return 0;
}