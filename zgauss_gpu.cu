// ============================================================================
//  zgauss_gpu.cu
//
//  Reference GPU implementation of ZGauss (the hexagonal variant of the
//  Marsaglia polar method) on CUDA.  Each thread emits TWO standard
//  normal samples per iteration (one (X, Y) pair) using a per-thread
//  Hybrid Tausworthe uniform PRNG (GPU Gems 3, ch. 37).
//
//  Algorithm sketch (per thread, grid-stride loop):
//    1. draw (w, v) ~ Uniform[0, 3) x Uniform[0, 1)
//    2. wi = floor(w);  u = w - wi;  s = u^2 + v^2 - u v
//    3. reject while (s >= 0.75 || s == 0)
//    4. s = sqrt(-1.5 * (log s + log(4/3)) / s)
//    5. emit the (X, Y) pair determined by the rhombus index wi in {0,1,2}
//
//  Build (after uncommenting the main() driver at the bottom):
//    nvcc -O3 -use_fast_math -arch=sm_89 zgauss_gpu.cu -o zgauss_gpu
//    (use the compute capability of your GPU; sm_89 = RTX 40-series)
// ============================================================================

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// ============================================================================
//  Hybrid Tausworthe PRNG -- per-thread, ~2^121 period
// ============================================================================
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

// Per-(tid, stream) seeding via SplitMix64 with disjoint 32-bit fields.
__device__ __forceinline__ unsigned long long
splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ void
taus_seed(unsigned counter_a, unsigned counter_b,
          unsigned &z1, unsigned &z2,
          unsigned &z3, unsigned &z4) {
    unsigned long long key =
        ((unsigned long long)counter_a << 32) | counter_b;
    unsigned long long h = splitmix64(key);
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
//  ZGauss kernel:  two samples per output pair, matching the CPU reference
//  zgauss_cpu.cpp (returned value + spare) so the cost per sample is directly
//  comparable with Box-Muller and ZGauss8.
// ============================================================================
__global__ void kernel_zgauss(float* __restrict__ output, int n_pairs) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    // Per-thread PRNG state.  Each thread gets a unique 4-tuple of seeds
    // so different threads generate different sequences (critical: if
    // they shared state the output would be highly correlated).
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 3u, z1, z2, z3, z4);

    // ln(4/3) -- the hexagon-to-disk Jacobian correction.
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
        } while (s >= 0.75f || s == 0.0f);   // hexagonal acceptance test

        // Polar-transform prefactor.
        // The rejection test gives s < 3/4, hence log(s) + LN43 < 0 in exact
        // arithmetic; under -use_fast_math the __logf intrinsic can still
        // round that sum to >= 0 for s within ~1 ulp of 0.75, which would
        // make sqrtf() return NaN.  The clamp is exact at the boundary.
        float rad = -1.5f * (logf(s) + LN43) / s;
        s = sqrtf(fmaxf(rad, 0.0f));

        // Output pair, exactly as in the CPU reference:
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
        output[idx * 2]     = x;
        output[idx * 2 + 1] = y;
    }
}

// ============================================================================
//  Example driver: launch the kernel, copy a few samples back, print them.
//
//  Uncomment the main() wrapper below and build with the kernel
//  definition above to verify the implementation on your GPU.
// ============================================================================
/*
int main() {
    const int N_PAIRS = 4;
    const int N       = N_PAIRS * 2;
    float* d_output = nullptr;
    cudaMalloc(&d_output, N * sizeof(float));

    const int THREADS = 32;
    const int BLOCKS  = 1;
    kernel_zgauss<<<BLOCKS, THREADS>>>(d_output, N_PAIRS);
    cudaDeviceSynchronize();

    float h_output[N];
    cudaMemcpy(h_output, d_output, N * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N; ++i) std::printf("%+.6f\n", h_output[i]);

    cudaFree(d_output);
    return 0;
}
*/
