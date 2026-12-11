// ============================================================================
//  zgauss8_gpu.cu
//
//  Reference GPU implementation of ZGauss8 (the octagonal variant of
//  the Marsaglia polar method) on CUDA.  Each thread emits TWO
//  standard normal samples per iteration (one (X, Y) pair) using a
//  per-thread Hybrid Tausworthe uniform PRNG.
//
//  Algorithm sketch (per thread, grid-stride loop):
//    1. draw (w, v) ~ Uniform[0, 4) x Uniform[0, 1)
//    2. u = w - floor(w);  reflect iff (u + v > 1)
//    3. s = u^2 + v^2 + sqrt(2) u v
//    4. reject while (s >= (2 + sqrt(2))/4 || s == 0)
//    5. s = sqrt(-2 * (log s + 0.1583...) / s)
//    6. a = (u + v/sqrt(2)) * s,  b = v/sqrt(2) * s
//    7. 4-way output mapping, identical to the CPU reference:
//         wi = 0 -> (X, Y) = ( b,  a)
//         wi = 1 -> (X, Y) = (-b,  a)
//         wi = 2 -> (X, Y) = ( a,  b)
//         wi = 3 -> (X, Y) = ( a, -b)
//
//  Both the ordering and the sign matter: the four cases cover the eight
//  45-degree sectors of the (X, Y) plane once each, so each emitted pair
//  is an independent 2-D standard normal.  A sign-only rule "(a, +-b)"
//  would leave |X| >= |Y| with probability 1 and correlate (X^2, Y^2).
//
//  Build:  nvcc -O3 -use_fast_math -arch=sm_89 zgauss8_gpu.cu -o zgauss8_gpu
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
//  ZGauss8 kernel:  one (a, b) pair per thread per iteration
// ============================================================================
__global__ void kernel_zgauss8(float* __restrict__ output, int n_pairs) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    // Per-thread PRNG state.  Seeds offset from the ZGauss kernel to
    // avoid an accidental alignment between the two streams.
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 5u, z1, z2, z3, z4);

    // Octagon geometry constants
    const float OCT_BOUND = 0.8535533905932737f;   // (2 + sqrt(2))/4
    const float OCT_LOG   = 0.15834718382037496f;  // -log((2 + sqrt(2))/4)
    const float R_SQRT2   = 1.4142135623730951f;   // sqrt(2)
    const float R_SQRT2_2 = 0.7071067811865476f;   // sqrt(2)/2

    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, w, s;
        do {
            // Draw w in [0, 4) (region index) and v in [0, 1)
            w = taus_uniform(z1, z2, z3, z4) * 4.0f;
            v = taus_uniform(z1, z2, z3, z4);
            // (int) cast of a non-negative float < 2^31 is identical
            // to floor() and saves a library call.
            u = w - (float)(int)w;
            // Branch-free fold: subtract 1 iff u + v > 1, mapping
            // [0, 1)^2 onto the opposite-triangle pair T U (-T).
            float adj = (u + v > 1.0f) ? 1.0f : 0.0f;
            u -= adj;
            v -= adj;
            // Octagonal acceptance test:  s < (2 + sqrt(2))/4
            s = u * u + v * v + R_SQRT2 * u * v;
        } while (s >= OCT_BOUND || s == 0.0f);

        // Polar-transform prefactor in the local (u, v) frame.
        // The rejection test guarantees s < OCT_BOUND, so
        // log(s) + OCT_LOG < 0 in exact arithmetic; under -use_fast_math
        // the __logf intrinsic can still round it to >= 0 for s within
        // ~1 ulp of OCT_BOUND, which would make sqrtf() return NaN.  The
        // clamp is exact at the boundary (the true prefactor -> 0 there).
        float rad = -2.0f * (logf(s) + OCT_LOG) / s;
        s = sqrtf(fmaxf(rad, 0.0f));

        // Output pair in the unrotated frame.
        float a = (u + v * R_SQRT2_2) * s;
        float b = v * R_SQRT2_2 * s;
        int   wi = (int)w;

        // The 4-way CPU switch, written branch-free: bsign flips the sign
        // of b for odd wi, hi decides whether a or b is written first.
        const float bsign = 1.0f - 2.0f * (float)(wi & 1);
        const float bs    = b * bsign;
        const bool  hi    = (wi >> 1) != 0;
        output[idx * 2]     = hi ? a  : bs;
        output[idx * 2 + 1] = hi ? bs : a;
    }
}

// ============================================================================
//  Example driver: launch the kernel, copy a few samples back, print them.
// ============================================================================
/*
int main() {
    const int N_PAIRS = 4;
    const int N       = N_PAIRS * 2;
    float* d_output = nullptr;
    cudaMalloc(&d_output, N * sizeof(float));

    const int THREADS = 32;
    const int BLOCKS  = 1;
    kernel_zgauss8<<<BLOCKS, THREADS>>>(d_output, N_PAIRS);
    cudaDeviceSynchronize();

    float h_output[N];
    cudaMemcpy(h_output, d_output, N * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N; ++i) std::printf("%+.6f\n", h_output[i]);

    cudaFree(d_output);
    return 0;
}
*/
