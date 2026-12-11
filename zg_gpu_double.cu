// ============================================================================
//  zg_gpu_double.cu -- milestone C5, double-precision variants.
//
//  The paper's kernels run in single precision, which is what a Monte Carlo /
//  MD noise source actually needs: the transform maps uniforms to normals and
//  the sampling error dominates any 1e-7 relative rounding.  Still, it is
//  worth knowing what double costs, because "just use double" is the obvious
//  objection to a float kernel.
//
//  On a consumer GeForce (cc 8.9, RTX 4060 Laptop) the FP64 rate is 1/64 of
//  FP32, so these numbers are expected to be dramatically worse than the float
//  kernels in zg_gpu.cu.  They are reported here as the measured ratio, not
//  as an estimate.
//
//  The rejection test and the pair mapping are byte-for-byte the float
//  versions with `float` -> `double`; only the output buffer is float, so the
//  STORE cost stays the same and the comparison isolates arithmetic.
//
//  Build:
//    nvcc -O3 -use_fast_math -arch=sm_89 zg_gpu_double.cu -o zg_gpu_double.exe
// ============================================================================
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do {                                          \
    cudaError_t _e = (call);                                            \
    if (_e != cudaSuccess) {                                            \
        std::fprintf(stderr, "CUDA error %s:%d : %s\n", __FILE__,      \
                     __LINE__, cudaGetErrorString(_e));                 \
        std::exit(1);                                                   \
    }                                                                   \
} while (0)

// Reuse the float kernels, their validator and the timing harness from
// zg_gpu.cu without dragging in its main().
#define main zg_gpu_main_unused
#include "zg_gpu.cu"
#undef main

// zg_gpu.cu has its own median_of(), but nothing there calls it (summarise()
// does the same job inline), so it was removed to silence an unused-function
// warning.  This translation unit does need it.
static double median_of(std::vector<double> ms) {
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

// ---------------------------------------------------------------------------
//  Double-precision variants
// ---------------------------------------------------------------------------
__global__ void kernel_marsaglia_d(float* __restrict__ output, int n_pairs) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 1u, z1, z2, z3, z4);
    for (int idx = tid; idx < n_pairs; idx += total) {
        double u, v, s;
        do {
            u = (double)taus_uniform(z1, z2, z3, z4) * 2.0 - 1.0;
            v = (double)taus_uniform(z1, z2, z3, z4) * 2.0 - 1.0;
            s = u * u + v * v;
        } while (s >= 1.0 || s == 0.0);
        const double f = sqrt(-2.0 * log(s) / s);
        output[idx * 2]     = (float)(u * f);
        output[idx * 2 + 1] = (float)(v * f);
    }
}

__global__ void kernel_box_muller_d(float* __restrict__ output, int n_samples) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 2u, z1, z2, z3, z4);
    const double TWO_PI = 6.28318530717958647692;
    for (int idx = tid; idx < n_samples / 2; idx += total) {
        double u0 = (double)taus_uniform(z1, z2, z3, z4);
        const double u1 = (double)taus_uniform(z1, z2, z3, z4);
        if (u0 < 1e-7) u0 = 1e-7;
        const double r  = sqrt(-2.0 * log(u0));
        const double th = TWO_PI * u1;
        output[idx * 2]     = (float)(r * sin(th));
        output[idx * 2 + 1] = (float)(r * cos(th));
    }
}

__global__ void kernel_zgauss_d(float* __restrict__ output, int n_pairs) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 3u, z1, z2, z3, z4);
    const double LN43        = 0.28768207245178085;
    const double R_SQRT3_INV = 0.57735026918962576;
    for (int idx = tid; idx < n_pairs; idx += total) {
        double u, v, w, s;
        int    wi;
        do {
            w  = (double)taus_uniform(z1, z2, z3, z4) * 3.0;
            v  = (double)taus_uniform(z1, z2, z3, z4);
            wi = (int)w;
            u  = w - (double)wi;
            s  = u * u + v * v - u * v;
        } while (s >= 0.75 || s == 0.0);
        // In double the __logf hazard does not exist (log() is IEEE-accurate
        // and s < 3/4 strictly), but the clamp is kept so the code is the
        // same shape as the float kernel and cannot diverge silently.
        double rad = -1.5 * (log(s) + LN43) / s;
        s = sqrt(fmax(rad, 0.0));
        double x, y;
        if (wi == 0)      { x =  v * s;         y = (2.0 * u - v) * R_SQRT3_INV * s; }
        else if (wi == 1) { x = -v * s;         y = (2.0 * u - v) * R_SQRT3_INV * s; }
        else              { x = (u - v) * s;    y = (-u - v) * R_SQRT3_INV * s; }
        output[idx * 2]     = (float)x;
        output[idx * 2 + 1] = (float)y;
    }
}

__global__ void kernel_zgauss8_d(float* __restrict__ output, int n_pairs) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 4u, z1, z2, z3, z4);
    const double OCT_BOUND = 0.8535533905932737;
    const double OCT_LOG   = 0.15834718382037496;
    const double R_SQRT2   = 1.4142135623730951;
    const double R_SQRT2_2 = 0.7071067811865476;
    for (int idx = tid; idx < n_pairs; idx += total) {
        double u, v, w, s;
        do {
            w = (double)taus_uniform(z1, z2, z3, z4) * 4.0;
            v = (double)taus_uniform(z1, z2, z3, z4);
            u = w - (double)(int)w;
            const double adj = (u + v > 1.0) ? 1.0 : 0.0;
            u -= adj;
            v -= adj;
            s = u * u + v * v + R_SQRT2 * u * v;
        } while (s >= OCT_BOUND || s == 0.0);
        double rad = -2.0 * (log(s) + OCT_LOG) / s;
        s = sqrt(fmax(rad, 0.0));
        const double a = (u + v * R_SQRT2_2) * s;
        const double b = v * R_SQRT2_2 * s;
        const int    wi = (int)w;
        const double bsign = 1.0 - 2.0 * (double)(wi & 1);
        const double bs    = b * bsign;
        const bool   hi    = (wi >> 1) != 0;
        output[idx * 2]     = (float)(hi ? a  : bs);
        output[idx * 2 + 1] = (float)(hi ? bs : a);
    }
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);
    std::printf("  %d SMs, compute capability %d.%d\n",
                prop.multiProcessorCount, prop.major, prop.minor);

    const int THREADS = 256;
    const int BLOCKS  = 256;
    // The double kernels are ~1-2 orders of magnitude slower than the float
    // ones, so N is smaller; ns/sample is normalised by the real count.
    const long long CHUNK   = 40000000LL;      // 160 MB per launch
    const int       LAUNCHES = 5;
    const int       TRIALS  = 10;

    float* d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_output, CHUNK * sizeof(float)));

    // ---- validation of the double kernels --------------------------------
    const long N_VALID = 200000;
    std::vector<float> h(N_VALID);
    int stat_failures = 0, pair_failures = 0;

    auto validate = [&](const char* name, auto&& launch) {
        CUDA_CHECK(cudaMemset(d_output, 0, N_VALID * sizeof(float)));
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h.data(), d_output, N_VALID * sizeof(float),
                              cudaMemcpyDeviceToHost));
        if (!validate_gpu(name, h)) ++stat_failures;
        if (!validate_pairs(name, h)) ++pair_failures;
    };

    std::printf("\n############  DOUBLE-PRECISION VALIDATION  (N = %ld)  ############\n",
                N_VALID);
    validate("marsaglia (double)",
             [&]() { kernel_marsaglia_d<<<BLOCKS, THREADS>>>(d_output, (int)(N_VALID / 2)); });
    validate("box_muller (double)",
             [&]() { kernel_box_muller_d<<<BLOCKS, THREADS>>>(d_output, (int)N_VALID); });
    validate("zgauss (double)",
             [&]() { kernel_zgauss_d<<<BLOCKS, THREADS>>>(d_output, (int)(N_VALID / 2)); });
    validate("zgauss8 (double)",
             [&]() { kernel_zgauss8_d<<<BLOCKS, THREADS>>>(d_output, (int)(N_VALID / 2)); });

    // ---- float vs double --------------------------------------------------
    std::printf("\n\n############  FLOAT vs DOUBLE  (N = %lld, %d interleaved trials)  ############\n",
                CHUNK * LAUNCHES, TRIALS);
    std::printf("  Output is float in BOTH columns, so only the arithmetic differs.\n");
    std::printf("  store share is not re-measured here; see zg_gpu.exe.\n\n");

    struct Row {
        std::string          name;
        std::function<void()> f;
        std::function<void()> d;
    };
    const std::vector<Row> rows = {
        { "Marsaglia (polar)",
          [&]() { for (int l = 0; l < LAUNCHES; ++l)
                      kernel_marsaglia<false><<<BLOCKS, THREADS>>>(
                          d_output, (int)(CHUNK / 2), nullptr); },
          [&]() { for (int l = 0; l < LAUNCHES; ++l)
                      kernel_marsaglia_d<<<BLOCKS, THREADS>>>(
                          d_output, (int)(CHUNK / 2)); } },
        { "Box-Muller",
          [&]() { for (int l = 0; l < LAUNCHES; ++l)
                      kernel_box_muller<false><<<BLOCKS, THREADS>>>(
                          d_output, (int)CHUNK, nullptr); },
          [&]() { for (int l = 0; l < LAUNCHES; ++l)
                      kernel_box_muller_d<<<BLOCKS, THREADS>>>(
                          d_output, (int)CHUNK); } },
        { "zgauss (hexagonal polar)",
          [&]() { for (int l = 0; l < LAUNCHES; ++l)
                      kernel_zgauss<false><<<BLOCKS, THREADS>>>(
                          d_output, (int)(CHUNK / 2), nullptr); },
          [&]() { for (int l = 0; l < LAUNCHES; ++l)
                      kernel_zgauss_d<<<BLOCKS, THREADS>>>(
                          d_output, (int)(CHUNK / 2)); } },
        { "zgauss8 (octagonal polar)",
          [&]() { for (int l = 0; l < LAUNCHES; ++l)
                      kernel_zgauss8<false><<<BLOCKS, THREADS>>>(
                          d_output, (int)(CHUNK / 2), nullptr); },
          [&]() { for (int l = 0; l < LAUNCHES; ++l)
                      kernel_zgauss8_d<<<BLOCKS, THREADS>>>(
                          d_output, (int)(CHUNK / 2)); } },
    };

    // Warm-up
    for (auto& r : rows) { r.f(); r.d(); }
    CUDA_CHECK(cudaDeviceSynchronize());

    const long long total_n = CHUNK * LAUNCHES;
    std::vector<std::vector<double>> msf(rows.size()), msd(rows.size());
    for (int t = 0; t < TRIALS; ++t) {
        for (size_t k = 0; k < rows.size(); ++k) {
            double m = 0.0;
            time_one(rows[k].f, m); msf[k].push_back(m);
            time_one(rows[k].d, m); msd[k].push_back(m);
        }
    }

    std::printf("  %-28s %12s %12s %10s\n", "Algorithm", "float ns", "double ns", "ratio");
    std::printf("  %-28s %12s %12s %10s\n", "----------------------------",
                "------------", "------------", "----------");
    std::FILE* cf = std::fopen("data/bench_gpu_double.csv", "w");
    if (cf)
        std::fprintf(cf, "kernel,N,float_ns_per_sample,double_ns_per_sample,"
                         "ratio,trials\n");
    for (size_t k = 0; k < rows.size(); ++k) {
        const double nf = median_of(msf[k]) * 1e6 / (double)total_n;
        const double nd = median_of(msd[k]) * 1e6 / (double)total_n;
        std::printf("  %-28s %12.4f %12.4f %9.1fx\n",
                    rows[k].name.c_str(), nf, nd, nd / nf);
        if (cf)
            std::fprintf(cf, "\"%s\",%lld,%.6f,%.6f,%.3f,%d\n",
                         rows[k].name.c_str(), total_n, nf, nd, nd / nf, TRIALS);
    }
    if (cf) {
        std::fclose(cf);
        std::printf("\n  wrote data/bench_gpu_double.csv\n");
    } else {
        std::printf("\n  !! could not open data/bench_gpu_double.csv\n");
    }

    CUDA_CHECK(cudaFree(d_output));
    if (stat_failures > 0 || pair_failures > 0) {
        std::printf("\n!! %d marginal and %d pair check(s) FAILED\n",
                    stat_failures, pair_failures);
        return 1;
    }
    return 0;
}
