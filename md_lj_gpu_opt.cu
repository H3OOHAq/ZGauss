// ============================================================================
//  md_lj_gpu_opt.cu -- Fused persistent-kernel + shared-memory + in-situ RNG
//                      CUDA Langevin LJ-MD benchmark (N = 216 particles).
//
//  Compared to md_lj_gpu.cu (4 kernel launches/step = 200,000 launches per
//  production run, ~1472-1540 ms), this version:
//    1. Keeps all 216 particles (x, y, z, vx, vy, vz, fx, fy, fz) in registers
//       and shared memory inside a SINGLE persistent block (<<<1, 256>>>).
//    2. Generates Gaussian thermostat noise IN-SITU in registers using the
//       optimized device functions (zero global-memory RNG buffer traffic).
//    3. Runs all 50,000 production steps in ONE kernel launch, recording all
//       1,000 KE samples (every 50 steps) and 100 RDF snapshots (every 500
//       steps) directly on-device.
//    4. Fixes the block-wide COM-velocity reduction (uses shared memory across
//       all 216 threads rather than warp-only shfl_down_sync).
//
//  Build:
//    nvcc -O3 -use_fast_math -arch=sm_89 md_lj_gpu_opt.cu -o md_lj_gpu_opt.exe
// ============================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define CUDA_CHECK(call) do {                                          \
    cudaError_t _e = (call);                                           \
    if (_e != cudaSuccess) {                                           \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n",                 \
                     __FILE__, __LINE__, cudaGetErrorString(_e));      \
        std::exit(1);                                                  \
    }                                                                  \
} while (0)

// Exact same physical parameters as md_lj.cpp / md_lj_gpu.cu
static constexpr int    N        = 216;
static constexpr double L_D      = 6.32;
static constexpr double RC       = 2.5;
static constexpr double GAMMA    = 1.0;
static constexpr double DT       = 0.005;
static constexpr int    N_WARMUP = 5000;
static constexpr int    N_STEPS  = 50000;
static constexpr int    KE_EVERY = 50;    // 1000 KE samples
static constexpr int    RDF_EVERY = 500;  // 100 RDF snapshots
static constexpr int    G_BINS   = 200;
static constexpr float  G_MIN    = 0.5f;
static constexpr float  G_DR     = (float)((RC - 0.5) / G_BINS);

static constexpr float L_F       = (float)L_D;
static constexpr float INV_L_F   = 1.0f / L_F;
static constexpr float RC2_F     = (float)(RC * RC);
static constexpr float DT_F      = (float)DT;
static constexpr float HDT_F     = 0.5f * DT_F;
static constexpr float GAMMA_F   = (float)GAMMA;
static constexpr float KT_FACTOR = 0.07071067811865475f; // sqrt(0.005)

// 4 threads cooperate on each particle's 216-neighbor force loop (54 iters/thread)
static constexpr int SUB = 4;
static constexpr int BLOCK_THREADS = N * SUB; // 864 threads = 27 warps

// ---------------------------------------------------------------------------
//  Per-thread Hybrid Tausworthe PRNG + SplitMix64 seeding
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
//  In-situ Optimized Gaussian Pair Generators (templated by GenId)
//    0 = Marsaglia, 1 = Box-Muller, 2 = ZGauss, 3 = ZGauss8
// ---------------------------------------------------------------------------
template <int GEN>
__device__ __forceinline__ float2 gen_pair(unsigned &z1, unsigned &z2,
                                           unsigned &z3, unsigned &z4);

template <>
__device__ __forceinline__ float2 gen_pair<0>(unsigned &z1, unsigned &z2,
                                              unsigned &z3, unsigned &z4) {
    const float NEG_2LN2 = -1.3862943611198906f;
    float u, v, s;
    do {
        u = taus_uniform(z1, z2, z3, z4) * 2.0f - 1.0f;
        v = taus_uniform(z1, z2, z3, z4) * 2.0f - 1.0f;
        s = fmaf(u, u, v * v);
    } while (s >= 1.0f || s < 1e-30f);
    float f = sqrtf(fmaxf(NEG_2LN2 * __log2f(s), 0.0f)) * rsqrtf(s);
    return make_float2(u * f, v * f);
}

template <>
__device__ __forceinline__ float2 gen_pair<1>(unsigned &z1, unsigned &z2,
                                              unsigned &z3, unsigned &z4) {
    const float TWO_PI   =  6.28318530717958647692f;
    const float NEG_2LN2 = -1.3862943611198906f;
    float u0 = fmaxf(taus_uniform(z1, z2, z3, z4), 1e-7f);
    float u1 = taus_uniform(z1, z2, z3, z4);
    float r  = sqrtf(NEG_2LN2 * __log2f(u0));
    float s, c;
    __sincosf(TWO_PI * u1, &s, &c);
    return make_float2(r * s, r * c);
}

template <>
__device__ __forceinline__ float2 gen_pair<2>(unsigned &z1, unsigned &z2,
                                              unsigned &z3, unsigned &z4) {
    const float NEG_1P5_LN2 = -1.0397207708399179f;
    const float LOG2_4_3    =  0.4150374992788438f;
    const float R_SQRT3_INV =  0.57735026918962576f;
    float u, v, w, s;
    int wi;
    do {
        w  = taus_uniform(z1, z2, z3, z4) * 3.0f;
        v  = taus_uniform(z1, z2, z3, z4);
        wi = (int)w;
        u  = w - (float)wi;
        s  = fmaf(u, u - v, v * v);
    } while (s >= 0.75f || s < 1e-30f);
    float scale = sqrtf(fmaxf(NEG_1P5_LN2 * (__log2f(s) + LOG2_4_3), 0.0f)) * rsqrtf(s);
    const bool is2 = (wi == 2);
    const float xr = is2 ? (u - v) : ((wi == 0) ? v : -v);
    const float yr = is2 ? (-u - v) : fmaf(2.0f, u, -v);
    return make_float2(xr * scale, yr * (R_SQRT3_INV * scale));
}

template <>
__device__ __forceinline__ float2 gen_pair<3>(unsigned &z1, unsigned &z2,
                                              unsigned &z3, unsigned &z4) {
    const float OCT_BOUND =  0.8535533905932737f;
    const float LOG2_R2   =  0.2284467166702418f;
    const float NEG_2LN2  = -1.3862943611198906f;
    const float R_SQRT2   =  1.4142135623730951f;
    const float R_SQRT2_2 =  0.7071067811865476f;
    const float INV_2P30  =  9.313225746154785e-10f;
    float u, v, s;
    unsigned wi;
    do {
        unsigned r0 = taus_u32(z1, z2, z3, z4);
        wi = r0 >> 30;
        u  = (float)(r0 & 0x3FFFFFFFu) * INV_2P30;
        v  = taus_uniform(z1, z2, z3, z4);
        float adj = (u + v > 1.0f) ? 1.0f : 0.0f;
        u -= adj;
        v -= adj;
        s = fmaf(u, fmaf(R_SQRT2, v, u), v * v);
    } while (s >= OCT_BOUND || s < 1e-30f);
    float scale = sqrtf(fmaxf(NEG_2LN2 * (__log2f(s) + LOG2_R2), 0.0f)) * rsqrtf(s);
    float bv = v * R_SQRT2_2;
    float a  = (u + bv) * scale;
    float b  = bv * scale;
    float bs = (wi & 1u) ? -b : b;
    bool  hi = (wi >> 1) != 0u;
    return make_float2(hi ? a : bs, hi ? bs : a);
}

// ---------------------------------------------------------------------------
//  Fused Persistent LJ-MD Kernel (1 block of 864 threads = 4 threads/particle)
// ---------------------------------------------------------------------------
template <int GEN>
__global__ void kernel_lj_md_persistent(
    unsigned base_seed,
    int n_warmup,
    int n_steps,
    float* __restrict__ ke_out,      // [n_steps / KE_EVERY]
    unsigned* __restrict__ rdf_hist  // [G_BINS]
) {
    __shared__ float sx[N], sy[N], sz[N];
    __shared__ float s_red[256];

    const int tid    = threadIdx.x;
    const int i      = tid >> 2;      // particle index in [0, 215]
    const int sub    = tid & 3;       // lane within the 4-thread particle group
    const bool owner = (sub == 0);

    // Per-particle state (held in registers by owner thread, sub == 0)
    float xi = 0.0f, yi = 0.0f, zi = 0.0f;
    float vxi = 0.0f, vyi = 0.0f, vzi = 0.0f;
    float fxi = 0.0f, fyi = 0.0f, fzi = 0.0f;

    unsigned z1 = 0, z2 = 0, z3 = 0, z4 = 0;
    if (owner) {
        const float a = L_F / 6.0f;
        int ix = i % 6;
        int iy = (i / 6) % 6;
        int iz = i / 36;
        xi = (ix + 0.5f) * a;
        yi = (iy + 0.5f) * a;
        zi = (iz + 0.5f) * a;
        sx[i] = xi; sy[i] = yi; sz[i] = zi;

        taus_seed((unsigned)i, base_seed + (unsigned)GEN * 1009u, z1, z2, z3, z4);

        unsigned vz1, vz2, vz3, vz4;
        taus_seed(base_seed, (unsigned)i + 0x50000u, vz1, vz2, vz3, vz4);
        float2 p1 = gen_pair<1>(vz1, vz2, vz3, vz4);
        float2 p2 = gen_pair<1>(vz1, vz2, vz3, vz4);
        vxi = p1.x; vyi = p2.x; vzi = p2.y;
    }
    if (tid < G_BINS) rdf_hist[tid] = 0u;
    __syncthreads();

    // Remove centre-of-mass velocity (exact reduction over 216 owner threads)
    for (int axis = 0; axis < 3; ++axis) {
        if (tid < 256) s_red[tid] = 0.0f;
        __syncthreads();
        if (owner) s_red[i] = (axis == 0) ? vxi : (axis == 1 ? vyi : vzi);
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        if (owner) {
            float mean_v = s_red[0] / (float)N;
            if (axis == 0) vxi -= mean_v;
            else if (axis == 1) vyi -= mean_v;
            else vzi -= mean_v;
        }
        __syncthreads();
    }

    // Helper lambda-style force evaluation: 4 threads per particle, 54 iters each
    {
        float pxi = sx[i], pyi = sy[i], pzi = sz[i];
        float nf_x = 0.0f, nf_y = 0.0f, nf_z = 0.0f;
        #pragma unroll 4
        for (int j = sub; j < N; j += SUB) {
            float dx = pxi - sx[j];
            float dy = pyi - sy[j];
            float dz = pzi - sz[j];
            dx -= L_F * rintf(dx * INV_L_F);
            dy -= L_F * rintf(dy * INV_L_F);
            dz -= L_F * rintf(dz * INV_L_F);
            float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            if (r2 < RC2_F && r2 >= 1e-12f) {
                float r2i = 1.0f / r2;
                float r6i = r2i * r2i * r2i;
                float fmag = 24.0f * r2i * r6i * fmaf(2.0f, r6i, -1.0f);
                nf_x = fmaf(fmag, dx, nf_x);
                nf_y = fmaf(fmag, dy, nf_y);
                nf_z = fmaf(fmag, dz, nf_z);
            }
        }
        // Warp-level reduction across the 4 consecutive lanes (always same warp since 864 % 4 == 0)
        nf_x += __shfl_down_sync(0xFFFFFFFFu, nf_x, 2);
        nf_y += __shfl_down_sync(0xFFFFFFFFu, nf_y, 2);
        nf_z += __shfl_down_sync(0xFFFFFFFFu, nf_z, 2);
        nf_x += __shfl_down_sync(0xFFFFFFFFu, nf_x, 1);
        nf_y += __shfl_down_sync(0xFFFFFFFFu, nf_y, 1);
        nf_z += __shfl_down_sync(0xFFFFFFFFu, nf_z, 1);
        if (owner) { fxi = nf_x; fyi = nf_y; fzi = nf_z; }
    }
    __syncthreads();

    const int total_steps = n_warmup + n_steps;
    int ke_idx = 0;

    for (int step = 0; step < total_steps; ++step) {
        // 1. Half-kick 1 + Drift + PBC (owner thread generates 6 in-situ normals)
        float2 g0, g1, g2;
        if (owner) {
            g0 = gen_pair<GEN>(z1, z2, z3, z4);
            g1 = gen_pair<GEN>(z1, z2, z3, z4);
            g2 = gen_pair<GEN>(z1, z2, z3, z4);

            vxi = vxi + (fxi - GAMMA_F * vxi) * HDT_F + KT_FACTOR * g0.x;
            vyi = vyi + (fyi - GAMMA_F * vyi) * HDT_F + KT_FACTOR * g0.y;
            vzi = vzi + (fzi - GAMMA_F * vzi) * HDT_F + KT_FACTOR * g1.x;

            xi += vxi * DT_F;
            yi += vyi * DT_F;
            zi += vzi * DT_F;
            xi -= L_F * floorf(xi * INV_L_F);
            yi -= L_F * floorf(yi * INV_L_F);
            zi -= L_F * floorf(zi * INV_L_F);

            sx[i] = xi; sy[i] = yi; sz[i] = zi;
        }
        __syncthreads();

        // 2. 4-way Parallel Pairwise LJ Force Evaluation (54 iterations/thread)
        const bool do_rdf = (step >= n_warmup) && (((step - n_warmup + 1) % RDF_EVERY) == 0);
        float pxi = sx[i], pyi = sy[i], pzi = sz[i];
        float nf_x = 0.0f, nf_y = 0.0f, nf_z = 0.0f;
        #pragma unroll 4
        for (int j = sub; j < N; j += SUB) {
            float dx = pxi - sx[j];
            float dy = pyi - sy[j];
            float dz = pzi - sz[j];
            dx -= L_F * rintf(dx * INV_L_F);
            dy -= L_F * rintf(dy * INV_L_F);
            dz -= L_F * rintf(dz * INV_L_F);
            float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            if (r2 < RC2_F && r2 >= 1e-12f) {
                float r2i = 1.0f / r2;
                float r6i = r2i * r2i * r2i;
                float fmag = 24.0f * r2i * r6i * fmaf(2.0f, r6i, -1.0f);
                nf_x = fmaf(fmag, dx, nf_x);
                nf_y = fmaf(fmag, dy, nf_y);
                nf_z = fmaf(fmag, dz, nf_z);
                if (do_rdf && j > i) {
                    float r = sqrtf(r2);
                    int bin = (int)((r - G_MIN) / G_DR);
                    if (bin >= 0 && bin < G_BINS) atomicAdd(&rdf_hist[bin], 1u);
                }
            }
        }
        nf_x += __shfl_down_sync(0xFFFFFFFFu, nf_x, 2);
        nf_y += __shfl_down_sync(0xFFFFFFFFu, nf_y, 2);
        nf_z += __shfl_down_sync(0xFFFFFFFFu, nf_z, 2);
        nf_x += __shfl_down_sync(0xFFFFFFFFu, nf_x, 1);
        nf_y += __shfl_down_sync(0xFFFFFFFFu, nf_y, 1);
        nf_z += __shfl_down_sync(0xFFFFFFFFu, nf_z, 1);

        // 3. Half-kick 2
        if (owner) {
            fxi = nf_x; fyi = nf_y; fzi = nf_z;
            vxi = vxi + (fxi - GAMMA_F * vxi) * HDT_F + KT_FACTOR * g1.y;
            vyi = vyi + (fyi - GAMMA_F * vyi) * HDT_F + KT_FACTOR * g2.x;
            vzi = vzi + (fzi - GAMMA_F * vzi) * HDT_F + KT_FACTOR * g2.y;
        }

        // 4. Sample KE every 50 production steps
        if (step >= n_warmup && (((step - n_warmup + 1) % KE_EVERY) == 0)) {
            if (tid < 256) s_red[tid] = 0.0f;
            __syncthreads();
            if (owner) s_red[i] = 0.5f * (vxi * vxi + vyi * vyi + vzi * vzi);
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) s_red[tid] += s_red[tid + s];
                __syncthreads();
            }
            if (tid == 0) ke_out[ke_idx++] = s_red[0];
        }
        __syncthreads();
    }
}

template <int GEN>
static void run_one(const char* name, float* d_ke, unsigned* d_rdf) {
    const int n_ke = N_STEPS / KE_EVERY;
    const int n_rdf = N_STEPS / RDF_EVERY;

    // Warmup launch
    kernel_lj_md_persistent<GEN><<<1, BLOCK_THREADS>>>(20260704u, 100, 100, d_ke, d_rdf);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed run (median of 5 runs)
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    std::vector<float> times;
    for (int r = 0; r < 5; ++r) {
        CUDA_CHECK(cudaEventRecord(ev0));
        kernel_lj_md_persistent<GEN><<<1, BLOCK_THREADS>>>(20260704u, N_WARMUP, N_STEPS, d_ke, d_rdf);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    double wall_ms = times[2];

    // Copy back KE and RDF from the last run
    std::vector<float> h_ke(n_ke);
    std::vector<unsigned> h_rdf(G_BINS);
    CUDA_CHECK(cudaMemcpy(h_ke.data(), d_ke, n_ke * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rdf.data(), d_rdf, G_BINS * sizeof(unsigned), cudaMemcpyDeviceToHost));

    double sum_ke = 0.0;
    for (float v : h_ke) sum_ke += v;
    double mean_ke = sum_ke / n_ke;
    double mean_T  = 2.0 * mean_ke / (3.0 * N);

    // 20-block s.e.m.
    const int NB = 20, BS = n_ke / NB;
    double bmean[NB];
    for (int b = 0; b < NB; ++b) {
        double s = 0.0;
        for (int j = 0; j < BS; ++j) s += 2.0 * h_ke[b * BS + j] / (3.0 * N);
        bmean[b] = s / BS;
    }
    double var = 0.0;
    for (int b = 0; b < NB; ++b) var += (bmean[b] - mean_T) * (bmean[b] - mean_T);
    double sem_T = std::sqrt(var / (NB * (NB - 1)));

    // RDF peak
    double rho = N / (L_D * L_D * L_D);
    double peak_g = 0.0, peak_r = 0.0;
    for (int b = 0; b < G_BINS; ++b) {
        double r0 = G_MIN + b * G_DR;
        double r1 = r0 + G_DR;
        double vol = (4.0 / 3.0) * M_PI * (r1 * r1 * r1 - r0 * r0 * r0);
        double norm = 0.5 * N * rho * vol * n_rdf;
        double g = h_rdf[b] / norm;
        if (g > peak_g) { peak_g = g; peak_r = 0.5 * (r0 + r1); }
    }

    double samples_s = (6.0 * N * (N_WARMUP + N_STEPS)) / (wall_ms * 1e-3);
    std::printf("  %-12s  wall=%7.2f ms  samples/s=%.2e  <KE>=%6.2f  <T>=%.4f +/- %.4f  g(r)_peak=%.3f @ r=%.3f\n",
                name, wall_ms, samples_s, mean_ke, mean_T, sem_T, peak_g, peak_r);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

int main() {
    float *d_ke = nullptr;
    unsigned *d_rdf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ke,  (N_STEPS / KE_EVERY) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rdf, G_BINS * sizeof(unsigned)));

    std::printf("=== Fused Persistent-Kernel GPU LJ-MD (N=216, 5k warmup + 50k prod, median of 5) ===\n");
    run_one<0>("Marsaglia",  d_ke, d_rdf);
    run_one<1>("Box-Muller", d_ke, d_rdf);
    run_one<2>("ZGauss",     d_ke, d_rdf);
    run_one<3>("ZGauss8",    d_ke, d_rdf);

    CUDA_CHECK(cudaFree(d_ke));
    CUDA_CHECK(cudaFree(d_rdf));
    return 0;
}
