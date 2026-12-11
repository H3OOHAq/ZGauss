// ============================================================================
//  zg_data.cu -- data-extraction driver for ZGauss paper figures.
//
//  Runs each of the four GPU generators on a fixed grid and writes raw data
//  to CSV-like text files under data/.  No statistical analysis is performed
//  here -- Python/Matplotlib handles all visualisation downstream.
//
//  Outputs:
//    data/histograms.csv        -- 80 bins x [marsaglia, box_muller, zgauss, wallace]
//    data/qq_samples.csv         -- 4096 sorted samples per generator
//    data/moments_vs_n.csv       -- (gen, N, mean, stddev, skew, kurt) for N in 10^2..10^6
//    data/autocorr.csv           -- lag 0..63 autocorrelation per generator
//    data/bench_gpu_scaling.csv  -- (gen, N, ns_per_call) for N in {1M, 3M, 10M, 30M, 100M}
//
//  Build (RTX 4060 Laptop, sm_89):
//    "D:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
//    nvcc -O3 -use_fast_math -arch=sm_89 zg_data.cu -o zg_data.exe
// =========================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do {                                          \
    cudaError_t _e = (call);                                            \
    if (_e != cudaSuccess) {                                            \
        std::fprintf(stderr, "CUDA error at %s:%d : %s\n",             \
                     __FILE__, __LINE__, cudaGetErrorString(_e));       \
        std::exit(1);                                                   \
    }                                                                   \
} while (0)

// ----------------------------------------------------------------------------
//  Hybrid Tausworthe uniform PRNG  (identical to zg_gpu.cu)
// ----------------------------------------------------------------------------
__device__ __forceinline__ unsigned taus_step(unsigned &z, int S1, int S2,
                                              int S3, unsigned M) {
    unsigned b = (((z << S1) ^ z) >> S2);
    return z = (((z & M) << S3) ^ b);
}

__device__ __forceinline__ float taus_uniform(unsigned &z1, unsigned &z2,
                                              unsigned &z3, unsigned &z4) {
    return 2.3283064365387e-10f * (
        taus_step(z1, 13, 19, 12, 4294967294UL) ^
        taus_step(z2,  2, 25,  4, 4294967288UL) ^
        taus_step(z3,  3, 11, 17, 4294967280UL) ^
        (z4 = 1664525UL * z4 + 1013904223UL)
    );
}

// Milestone B1: per-(counter_a, counter_b) seeding.  The original scheme was
// z_i = tid * 0x9E3779B9 + const_i, so the four state words differed only by
// an additive constant.
__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ void taus_seed(unsigned counter_a, unsigned counter_b,
                                          unsigned &z1, unsigned &z2,
                                          unsigned &z3, unsigned &z4) {
    // Disjoint bit fields are required: with `(counter_a << 16) | counter_b`
    // any counter_b above 16 bits overlaps counter_a and distinct thread ids
    // collapse onto the same state (base_seed = 20260704 = 0x1352DC0 does).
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
//  Marsaglia polar method -- two samples per accepted point (u*f, v*f)
// ----------------------------------------------------------------------------
__global__ void kernel_marsaglia(float* __restrict__ output, int n_pairs) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 1u, z1, z2, z3, z4);

    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, s;
        do {
            u = taus_uniform(z1, z2, z3, z4) * 2.0f - 1.0f;
            v = taus_uniform(z1, z2, z3, z4) * 2.0f - 1.0f;
            s = u * u + v * v;
        } while (s >= 1.0f || s == 0.0f);
        float factor = sqrtf(-2.0f * logf(s) / s);
        output[idx * 2]     = u * factor;
        output[idx * 2 + 1] = v * factor;
    }
}

// ----------------------------------------------------------------------------
//  Box-Muller
// ----------------------------------------------------------------------------
__global__ void kernel_box_muller(float* __restrict__ output, int n_samples) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 2u, z1, z2, z3, z4);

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

// ----------------------------------------------------------------------------
//  zgauss  (hexagonal Marsaglia polar) -- two samples per accepted point
//
//  The output pair follows the CPU reference zgauss_cpu.cpp (returned value
//  and spare):
//      wi = 0 -> (X, Y) = ( v,      (2u - v)/sqrt(3)) * s
//      wi = 1 -> (X, Y) = (-v,      (2u - v)/sqrt(3)) * s
//      wi = 2 -> (X, Y) = ( u - v, (-u - v)/sqrt(3)) * s
// ----------------------------------------------------------------------------
__global__ void kernel_zgauss(float* __restrict__ output, int n_pairs) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 3u, z1, z2, z3, z4);

    const float LN43        = 0.28768207245178085f;
    const float R_SQRT3_INV = 0.57735026918962576f;   // 1/sqrt(3)

    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, w, s;
        int   wi;
        do {
            w  = taus_uniform(z1, z2, z3, z4) * 3.0f;
            v  = taus_uniform(z1, z2, z3, z4);
            wi = (int)w;
            u  = w - (float)wi;
            s  = u * u + v * v - u * v;
        } while (s >= 0.75f || s == 0.0f);

        // Same fast-math logf hazard as the octagonal kernel: s < 3/4 gives
        // log(s) + LN43 < 0 exactly, but __logf can round the sum to >= 0 for
        // s within ~1 ulp of 0.75 and sqrtf() would then return NaN.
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
        output[idx * 2]     = x;
        output[idx * 2 + 1] = y;
    }
}

// ----------------------------------------------------------------------------
//  zgauss8  (octagonal Marsaglia polar; two samples per thread)
//
//  Identical to kernel_zgauss8 in zg_gpu.cu:  4-way output mapping,
//  branch-free reflection, (int) cast instead of floorf, and the same
//  non-negative clamp on the polar prefactor.  See zg_gpu.cu for the
//  statistical justification of the case mapping.
// ----------------------------------------------------------------------------
__global__ void kernel_zgauss8(float* __restrict__ output, int n_pairs) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 4u, z1, z2, z3, z4);

    const float OCT_BOUND = 0.8535533905932737f;      // 1/R^2 = (2+sqrt(2))/4
    const float OCT_LOG   = 0.15834718382037496f;     // -log((2+sqrt(2))/4)
    const float R_SQRT2   = 1.4142135623730951f;
    const float R_SQRT2_2 = 0.7071067811865476f;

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

        // Same fast-math logf hazard as the hexagonal kernel above.
        float rad = -2.0f * (logf(s) + OCT_LOG) / s;
        s = sqrtf(fmaxf(rad, 0.0f));
        float a = (u + v * R_SQRT2_2) * s;
        float b = v * R_SQRT2_2 * s;
        int   wi = (int)w;
        // 4-way mapping, identical to the CPU reference:
        //   wi = 0 -> (X, Y) = ( b,  a)   wi = 1 -> (-b,  a)
        //   wi = 2 -> (X, Y) = ( a,  b)   wi = 3 -> ( a, -b)
        // A sign-only rule "(a, +-b)" would confine every pair to |X| >= |Y|.
        const float bsign = 1.0f - 2.0f * (float)(wi & 1);
        const float bs    = b * bsign;
        const bool  hi    = (wi >> 1) != 0;
        output[idx * 2]     = hi ? a  : bs;
        output[idx * 2 + 1] = hi ? bs : a;
    }
}

// ----------------------------------------------------------------------------
//  Wallace pool  (one block per pool; identical to zg_gpu.cu)
// ----------------------------------------------------------------------------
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

__global__ void kernel_wallace(float* __restrict__ output,
                               int n_per_block, unsigned base_seed) {
    __shared__ float pool[WAL_POOL];
    __shared__ float red[WAL_THREADS / 32];
    const int tid = threadIdx.x;

    // tid is block-local here, so fold in blockIdx or every block would seed
    // the same streams.
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)(blockIdx.x * blockDim.x + threadIdx.x), base_seed,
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

    // Per-block chi2 correction (GPU Gems 3 Listing 37-7 uses a per-(block,
    // loop) correction array).  The transform is orthogonal, so sum(pool^2) is
    // preserved exactly and the value drawn by the 1024-sample initialisation
    // (~ +-4.4% relative sd) persists for the whole block; a single global
    // constant cannot remove that scale mixture.  Measured over 8 pool seeds:
    // global 1.0043 -> chi-square mean 70.0, per-block scale -> 21.98
    // (df = 21, 95% critical 32.7).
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
    // GPU Gems 3 Listing 37-6.  The LCG advances once PER ELEMENT so the four
    // values a thread transforms come from four different pool positions;
    // reading four contiguous slots instead never mixes elements across
    // groups of four, and with an even pass count H^2 = -(swap 0<->1, 2<->3)
    // reduces the round-to-round map to a pure signed permutation.  For each
    // fixed j the map tid -> s_j(tid) is a bijection, so every pool value is
    // still read exactly once per pass.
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

// ============================================================================
//                              H O S T   U T I L
// ============================================================================

static std::vector<float> run_generator(
    const std::string& name,
    float* d_output,
    int THREADS, int BLOCKS,
    int n_samples
) {
    float* d_buf = d_output;
    // Pair-emitting kernels take a PAIR count.  Rounding up means 2*n_pairs
    // >= n_samples, so every requested sample is a genuinely generated value
    // (the one surplus slot is simply not copied back).
    const int n_pairs = (n_samples + 1) / 2;
    if      (name == "marsaglia")   kernel_marsaglia  <<<BLOCKS, THREADS>>>(d_buf, n_pairs);
    else if (name == "box_muller")  kernel_box_muller <<<BLOCKS, THREADS>>>(d_buf, n_samples);
    else if (name == "zgauss")      kernel_zgauss     <<<BLOCKS, THREADS>>>(d_buf, n_pairs);
    else if (name == "zgauss8")     kernel_zgauss8    <<<BLOCKS, THREADS>>>(d_buf, n_pairs);
    else if (name == "wallace") {
        const int n_per_round = WAL_POOL * 16;
        const int n_blocks    = (n_samples + n_per_round - 1) / n_per_round;
        const int n_per_block = ((n_samples / n_blocks + WAL_POOL - 1) / WAL_POOL) * WAL_POOL;
        kernel_wallace<<<n_blocks, WAL_THREADS>>>(d_buf, n_per_block, 20260704u);
    }
    else {
        std::fprintf(stderr, "unknown generator: %s\n", name.c_str());
        std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h(n_samples);
    CUDA_CHECK(cudaMemcpy(h.data(), d_buf, n_samples * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return h;
}

// ============================================================================
//                       D A T A   E X T R A C T I O N
// ============================================================================

static void write_histograms(
    float* d_output, int THREADS, int BLOCKS,
    int n_samples, int n_bins, double x_min, double x_max,
    const std::string& out_path
) {
    const double bin_w = (x_max - x_min) / n_bins;

    std::vector<std::string> gens = {"marsaglia", "box_muller", "zgauss", "zgauss8", "wallace"};
    std::vector<std::vector<long>> counts(gens.size(), std::vector<long>(n_bins, 0));
    std::vector<long> under(gens.size(), 0), over(gens.size(), 0);

    for (size_t gi = 0; gi < gens.size(); ++gi) {
        auto xs = run_generator(gens[gi], d_output, THREADS, BLOCKS, n_samples);
        for (float v : xs) {
            if (v < x_min) { under[gi]++; continue; }
            if (v >= x_max) { over[gi]++; continue; }
            int b = (int)((v - x_min) / bin_w);
            if (b < 0) b = 0;
            if (b >= n_bins) b = n_bins - 1;
            counts[gi][b]++;
        }
    }

    FILE* f = std::fopen(out_path.c_str(), "w");
    std::fprintf(f, "bin_center,marsaglia,box_muller,zgauss,zgauss8,wallace\n");
    for (int b = 0; b < n_bins; ++b) {
        double c = x_min + (b + 0.5) * bin_w;
        std::fprintf(f, "%.6f,%ld,%ld,%ld,%ld,%ld\n",
                     c, counts[0][b], counts[1][b], counts[2][b], counts[3][b], counts[4][b]);
    }
    std::fprintf(f, "# underflow:  marsaglia=%ld box_muller=%ld zgauss=%ld zgauss8=%ld wallace=%ld\n",
                 under[0], under[1], under[2], under[3], under[4]);
    std::fprintf(f, "# overflow:   marsaglia=%ld box_muller=%ld zgauss=%ld zgauss8=%ld wallace=%ld\n",
                 over[0], over[1], over[2], over[3], over[4]);
    std::fclose(f);
    std::printf("  wrote %s\n", out_path.c_str());
}

static void write_qq_samples(
    float* d_output, int THREADS, int BLOCKS,
    int n_samples, int n_keep,
    const std::string& out_path
) {
    std::vector<std::string> gens = {"marsaglia", "box_muller", "zgauss", "zgauss8", "wallace"};
    std::vector<std::vector<float>> sorted(gens.size());

    for (size_t gi = 0; gi < gens.size(); ++gi) {
        auto xs = run_generator(gens[gi], d_output, THREADS, BLOCKS, n_samples);
        std::sort(xs.begin(), xs.end());
        // Subsample evenly to n_keep points (preserves order).
        std::vector<float> sub(n_keep);
        for (int k = 0; k < n_keep; ++k) {
            long idx = (long)((double)k * (n_samples - 1) / (n_keep - 1));
            sub[k] = xs[idx];
        }
        sorted[gi] = std::move(sub);
    }

    FILE* f = std::fopen(out_path.c_str(), "w");
    std::fprintf(f, "quantile_index,marsaglia,box_muller,zgauss,zgauss8,wallace\n");
    for (int k = 0; k < n_keep; ++k) {
        std::fprintf(f, "%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", k,
                     sorted[0][k], sorted[1][k], sorted[2][k], sorted[3][k], sorted[4][k]);
    }
    std::fclose(f);
    std::printf("  wrote %s\n", out_path.c_str());
}

static double compute_mean(const std::vector<float>& xs) {
    double s = 0;
    for (float v : xs) s += v;
    return s / xs.size();
}
static double compute_stddev(const std::vector<float>& xs, double mean) {
    double s = 0;
    for (float v : xs) { double d = v - mean; s += d * d; }
    return std::sqrt(s / (xs.size() - 1));
}
static double compute_skew(const std::vector<float>& xs, double mean, double sd) {
    double s = 0;
    for (float v : xs) { double d = (v - mean) / sd; s += d * d * d; }
    return s / xs.size();
}
static double compute_kurt(const std::vector<float>& xs, double mean, double sd) {
    double s = 0;
    for (float v : xs) { double d = (v - mean) / sd; s += d * d * d * d; }
    return s / xs.size() - 3.0;
}

static void write_moments_vs_n(
    float* d_output, int THREADS, int BLOCKS,
    const std::string& out_path
) {
    const int sizes[] = {100, 1000, 10000, 100000, 1000000};
    const int n_sizes = sizeof(sizes) / sizeof(sizes[0]);
    std::vector<std::string> gens = {"marsaglia", "box_muller", "zgauss", "zgauss8", "wallace"};

    FILE* f = std::fopen(out_path.c_str(), "w");
    std::fprintf(f, "generator,N,mean,stddev,skewness,excess_kurtosis\n");

    for (int si = 0; si < n_sizes; ++si) {
        int N = sizes[si];
        std::printf("  moments N=%d ...\n", N);
        for (size_t gi = 0; gi < gens.size(); ++gi) {
            // run_generator() rounds the pair count up internally, so every
            // one of the N requested samples is a genuinely generated value.
            auto xs = run_generator(gens[gi], d_output, THREADS, BLOCKS, N);
            double mean = compute_mean(xs);
            double sd   = compute_stddev(xs, mean);
            double sk   = compute_skew(xs, mean, sd);
            double ku   = compute_kurt(xs, mean, sd);
            std::fprintf(f, "%s,%d,%.6f,%.6f,%.6f,%.6f\n",
                         gens[gi].c_str(), N, mean, sd, sk, ku);
        }
    }
    std::fclose(f);
    std::printf("  wrote %s\n", out_path.c_str());
}

static void write_autocorr(
    float* d_output, int THREADS, int BLOCKS,
    int n_samples, int max_lag,
    const std::string& out_path
) {
    std::vector<std::string> gens = {"marsaglia", "box_muller", "zgauss", "zgauss8", "wallace"};
    std::vector<std::vector<double>> rho(gens.size(), std::vector<double>(max_lag + 1, 0.0));

    for (size_t gi = 0; gi < gens.size(); ++gi) {
        auto xs = run_generator(gens[gi], d_output, THREADS, BLOCKS, n_samples);
        // Standardise
        double mean = compute_mean(xs);
        double sd   = compute_stddev(xs, mean);
        std::vector<double> y(n_samples);
        for (int i = 0; i < n_samples; ++i) y[i] = (xs[i] - mean) / sd;

        // Autocorrelation via FFT:  rho[lag] = IFFT(FFT * conj(FFT)) / N, then normalise by rho[0].
        // We use a direct O(N * max_lag) computation; n_samples = 1M, max_lag = 64 -> ~64M ops, ~0.2 s.
        double c0 = 0;
        for (int i = 0; i < n_samples; ++i) c0 += y[i] * y[i];
        rho[gi][0] = 1.0;
        for (int lag = 1; lag <= max_lag; ++lag) {
            double c = 0;
            int N = n_samples - lag;
            for (int i = 0; i < N; ++i) c += y[i] * y[i + lag];
            rho[gi][lag] = c / c0;
        }
    }

    FILE* f = std::fopen(out_path.c_str(), "w");
    std::fprintf(f, "lag,marsaglia,box_muller,zgauss,zgauss8,wallace\n");
    for (int lag = 0; lag <= max_lag; ++lag) {
        std::fprintf(f, "%d,%.6e,%.6e,%.6e,%.6e,%.6e\n", lag,
                     rho[0][lag], rho[1][lag], rho[2][lag], rho[3][lag], rho[4][lag]);
    }
    std::fclose(f);
    std::printf("  wrote %s\n", out_path.c_str());

    // Milestone A5: report the NUMBER OF LAGS outside the white-noise band
    // rather than only the maximum |rho|.  Under white noise each lag exceeds
    // the 95% band with probability 0.05, so over max_lag lags the expected
    // count is 0.05 * max_lag (3.2 for 64 lags); the 95% upper bound is 7.
    const double band = 1.96 / std::sqrt((double)n_samples);
    std::printf("  lag exceedances beyond +-%.3e  (N = %d, %d lags;"
                " white-noise expectation %.1f, 95%% upper bound 7):\n",
                band, n_samples, max_lag, 0.05 * max_lag);
    for (size_t gi = 0; gi < gens.size(); ++gi) {
        int    ex     = 0;
        double maxabs = 0.0;
        int    argmax = 0;
        for (int lag = 1; lag <= max_lag; ++lag) {
            const double a = std::fabs(rho[gi][lag]);
            if (a > band) ++ex;
            if (a > maxabs) { maxabs = a; argmax = lag; }
        }
        std::printf("    %-12s : %2d / %d   (max |rho| = %.3e at lag %d)   [%s]\n",
                    gens[gi].c_str(), ex, max_lag, maxabs, argmax,
                    ex <= 7 ? "ok" : "!!");
    }
}

// One launch of the named generator.  Wallace cannot honour an arbitrary
// count exactly (it emits whole pools per block), so produced() below reports
// what is actually written and the timing divides by that, not by the request.
static void launch_gen(const std::string& name, float* d_output, int n_samples) {
    const int n_pairs = (n_samples + 1) / 2;
    if (name == "marsaglia")  kernel_marsaglia  <<<256, 256>>>(d_output, n_pairs);
    if (name == "box_muller") kernel_box_muller <<<256, 256>>>(d_output, n_samples);
    if (name == "zgauss")     kernel_zgauss     <<<256, 256>>>(d_output, n_pairs);
    if (name == "zgauss8")    kernel_zgauss8    <<<256, 256>>>(d_output, n_pairs);
    if (name == "wallace") {
        const int n_per_round = WAL_POOL * 16;
        const int n_blocks    = (n_samples + n_per_round - 1) / n_per_round;
        const int n_per_block = ((n_samples / n_blocks + WAL_POOL - 1) / WAL_POOL) * WAL_POOL;
        kernel_wallace<<<n_blocks, WAL_THREADS>>>(d_output, n_per_block, 20260704u);
    }
}

static long long produced_gen(const std::string& name, int n_samples) {
    if (name == "wallace") {
        const int n_per_round = WAL_POOL * 16;
        const int n_blocks    = (n_samples + n_per_round - 1) / n_per_round;
        const int n_per_block = ((n_samples / n_blocks + WAL_POOL - 1) / WAL_POOL) * WAL_POOL;
        return (long long)n_blocks * n_per_block;
    }
    if (name == "box_muller") return n_samples;
    return 2LL * ((n_samples + 1) / 2);
}

static double time_launch(const std::string& name, float* d_output, int n_samples) {
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(s));
    launch_gen(name, d_output, n_samples);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float v;
    CUDA_CHECK(cudaEventElapsedTime(&v, s, e));
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
    return (double)v;
}

static void write_bench_scaling(
    float* d_output, const std::string& out_path
) {
    const int sizes[] = {1000000, 3000000, 10000000, 30000000, 100000000};
    const int n_sizes = sizeof(sizes) / sizeof(sizes[0]);
    const int trials  = 15;
    std::vector<std::string> gens = {"marsaglia", "box_muller", "zgauss", "zgauss8", "wallace"};

    FILE* f = std::fopen(out_path.c_str(), "w");
    std::fprintf(f, "generator,N,ns_per_call,min_ns_per_call,max_ns_per_call,trials\n");

    for (int si = 0; si < n_sizes; ++si) {
        int N = sizes[si];
        std::printf("  benchmark N=%d ...\n", N);

        // Warm up every generator once at this size before any timing.
        for (size_t gi = 0; gi < gens.size(); ++gi) {
            for (int i = 0; i < 2; ++i) launch_gen(gens[gi], d_output, N);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // Round-robin over generators within each trial, for the same reason
        // the zg_gpu.cu sweep does it: block-ordered timing charges clock
        // drift to whichever kernel happens to run last, which manufactured a
        // 2.6x spurious gap between two arithmetically identical kernels.
        std::vector<std::vector<double>> ms(gens.size());
        for (auto& v : ms) v.reserve(trials);
        for (int t = 0; t < trials; ++t) {
            for (size_t gi = 0; gi < gens.size(); ++gi)
                ms[gi].push_back(time_launch(gens[gi], d_output, N));
        }

        for (size_t gi = 0; gi < gens.size(); ++gi) {
            const long long produced = produced_gen(gens[gi], N);
            std::vector<double> v = ms[gi];
            std::sort(v.begin(), v.end());
            const double med = v[trials / 2];
            std::fprintf(f, "%s,%d,%.6f,%.6f,%.6f,%d\n",
                         gens[gi].c_str(), N,
                         med * 1.0e6 / (double)produced,
                         v.front() * 1.0e6 / (double)produced,
                         v.back()  * 1.0e6 / (double)produced,
                         trials);
            std::printf("    %-12s %8d  %9.6f ns/call  (min %.6f, max %.6f, produced %lld)\n",
                        gens[gi].c_str(), N,
                        med * 1.0e6 / (double)produced,
                        v.front() * 1.0e6 / (double)produced,
                        v.back()  * 1.0e6 / (double)produced,
                        produced);
        }
    }
    std::fclose(f);
    std::printf("  wrote %s\n", out_path.c_str());
}

// ============================================================================
//                                  M A I N
// ============================================================================
int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (%d SMs, sm_%d%d)\n",
                prop.name, prop.multiProcessorCount, prop.major, prop.minor);

    const int THREADS = 256;
    const int BLOCKS  = 256;

    const int N_HIST    = 1000000;     // per generator for histograms
    const int N_QQ      = 1000000;     // per generator for sorted-sample dump
    const int N_QQ_KEEP = 4096;
    const int N_AC_N    = 1000000;     // per generator for autocorrelation
    const int N_AC_LAG  = 64;
    const int N_BENCH   = 100000000;   // peak benchmark workload

    float* d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_output, N_BENCH * sizeof(float)));

    std::printf("\n=== writing histograms (N=%d per generator) ===\n", N_HIST);
    write_histograms(d_output, THREADS, BLOCKS, N_HIST, 80, -5.0, 5.0,
                     "data/histograms.csv");

    std::printf("\n=== writing Q-Q samples (N=%d, keep %d) ===\n", N_QQ, N_QQ_KEEP);
    write_qq_samples(d_output, THREADS, BLOCKS, N_QQ, N_QQ_KEEP,
                     "data/qq_samples.csv");

    std::printf("\n=== writing moments vs N ===\n");
    write_moments_vs_n(d_output, THREADS, BLOCKS,
                       "data/moments_vs_n.csv");

    std::printf("\n=== writing autocorrelation (N=%d, lag=%d) ===\n", N_AC_N, N_AC_LAG);
    write_autocorr(d_output, THREADS, BLOCKS, N_AC_N, N_AC_LAG,
                   "data/autocorr.csv");

    std::printf("\n=== writing benchmark scaling ===\n");
    write_bench_scaling(d_output, "data/bench_gpu_scaling.csv");

    CUDA_CHECK(cudaFree(d_output));
    std::printf("\nDone.\n");
    return 0;
}