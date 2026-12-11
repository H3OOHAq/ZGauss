// ============================================================================
//  zg_gpu.cu -- CUDA versions of the same Gaussian random number generators
//
//  Algorithms:
//    1. Marsaglia (polar method)
//    2. Box-Muller     (used by the article, fast on GPU, no branching)
//    3. Wallace        (per-block pool in shared memory, Walsh-Hadamard 4x4
//                       transform + chi2 correction between refills)
//
//  All three use the same Hybrid Tausworthe uniform PRNG (per-thread state),
//  following GPU Gems 3 ch. 37 (Howes & Thomas, 2007).
//
//  Validation:  identical statistics to the CPU build (mean / std / moments /
//               KS / chi-square), but on N=200k float samples copied back to
//               the host.
//  Benchmark:   cudaEvent-based kernel timing, throughput reported both in
//               ns/sample and MSamples/sec.
//
//  Build:
//    "D:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
//    nvcc -O3 -use_fast_math -arch=sm_89 zg_gpu.cu -o zg_gpu.exe
//    (use sm_89 for RTX 4060; substitute your GPU's compute capability)
// ============================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

// ============================================================================
//                       E R R O R   C H E C K I N G
// ============================================================================
#define CUDA_CHECK(call) do {                                          \
    cudaError_t _e = (call);                                            \
    if (_e != cudaSuccess) {                                            \
        std::fprintf(stderr, "CUDA error at %s:%d : %s\n",             \
                     __FILE__, __LINE__, cudaGetErrorString(_e));       \
        std::exit(1);                                                   \
    }                                                                   \
} while (0)

// ============================================================================
//                       H Y B R I D   T A U S W O R T H E
//                       (uniform PRNG, per-thread state)
// ============================================================================
__device__ __forceinline__ unsigned taus_step(unsigned &z, int S1, int S2,
                                               int S3, unsigned M) {
    unsigned b = (((z << S1) ^ z) >> S2);
    return z = (((z & M) << S3) ^ b);
}

// Returns a uniform float in [0, 1) from a 4-component Tausworthe + LCG
// hybrid.  Period ~ 2^121.  Cheap (~8 instructions per call) and very
// friendly to GPU execution units.
__device__ __forceinline__ float taus_uniform(unsigned &z1, unsigned &z2,
                                               unsigned &z3, unsigned &z4) {
    return 2.3283064365387e-10f * (
        taus_step(z1, 13, 19, 12, 4294967294UL) ^
        taus_step(z2,  2, 25,  4, 4294967288UL) ^
        taus_step(z3,  3, 11, 17, 4294967280UL) ^
        (z4 = 1664525UL * z4 + 1013904223UL)
    );
}

// ---------------------------------------------------------------------------
//  Milestone B1 -- per-(tid, stream) seeding.
//
//  The original scheme was  z_i = tid * 0x9E3779B9 + const_i, so the four
//  state words differed only by an additive constant and the Tausworthe
//  components started from strongly related states.  Each (tid, stream) pair
//  now gets four independently hashed words instead.
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ void taus_seed(unsigned tid, unsigned stream,
                                          unsigned &z1, unsigned &z2,
                                          unsigned &z3, unsigned &z4) {
    // The two counters MUST occupy disjoint bit fields.  The earlier packing
    // `(tid << 16) | stream` overlapped whenever `stream` exceeded 16 bits,
    // which is exactly what happens with the Wallace kernels' base_seed
    // 20260704 = 0x1352DC0: the OR then masks off the low bits of `tid`, so
    // tid in {0,1,4,5} and {2,3,6,7} collapse onto the same state and the
    // Wallace pool came out with period-4 duplicates (measured: lag-1
    // autocorrelation +0.513, per-block chi-square 117).
    unsigned long long h = splitmix64(((unsigned long long)tid << 32) | stream);
    z1 = (unsigned)(h & 0xFFFFFFFFULL);
    z2 = (unsigned)(h >> 32);
    h  = splitmix64(h);
    z3 = (unsigned)(h & 0xFFFFFFFFULL);
    z4 = (unsigned)(h >> 32);
    // GPU Gems 3 ch. 37: the three Tausworthe state words must exceed 128.
    if (z1 < 128) z1 += 128;
    if (z2 < 128) z2 += 128;
    if (z3 < 128) z3 += 128;
}

// ---------------------------------------------------------------------------
//  Milestone C2 -- checksum-only mode.
//
//  Writing 4 bytes per sample at 50 GSamples/s is 200 GB/s of store traffic,
//  so the reported ns/sample is partly a memory-system number.  Templating
//  every kernel on CHECKSUM lets the identical arithmetic be measured with
//  only ONE float per thread reaching global memory, which separates the
//  arithmetic floor from the store bandwidth limit.  Sharing one source body
//  for both modes also means the two numbers can never drift apart.
// ---------------------------------------------------------------------------
template <bool CHECKSUM>
__device__ __forceinline__ void emit(float* __restrict__ output, long idx,
                                     float v, float& acc) {
    if (CHECKSUM) acc += v * v;
    else          output[idx] = v;
}

// ============================================================================
//                       K E R N E L S
// ============================================================================

// ----------------------------------------------------------------------------
//  1) Marsaglia polar method -- TWO samples per accepted point
//
//  An accepted (u, v) with s = u^2 + v^2 < 1 gives the jointly standard normal
//  pair (u*f, v*f).  Discarding the v*f half (the earlier implementation) makes
//  the per-sample cost roughly twice that of Box-Muller, which already emits
//  both halves, so the comparison in the benchmark was not like for like.
// ----------------------------------------------------------------------------
template <bool CHECKSUM>
__global__ void kernel_marsaglia(float* __restrict__ output, int n_pairs,
                                 float* __restrict__ checksum) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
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
        emit<CHECKSUM>(output, idx * 2,     u * factor, acc);
        emit<CHECKSUM>(output, idx * 2 + 1, v * factor, acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

// ----------------------------------------------------------------------------
//  2) Box-Muller -- two samples per pair (the article's choice for GPU: no
//     branching, just transcendentals, vectorises trivially).
// ----------------------------------------------------------------------------
template <bool CHECKSUM>
__global__ void kernel_box_muller(float* __restrict__ output, int n_samples,
                                  float* __restrict__ checksum) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 2u, z1, z2, z3, z4);

    const float TWO_PI = 6.28318530717958647692f;
    float acc = 0.0f;
    for (int idx = tid; idx < n_samples / 2; idx += total) {
        float u0 = taus_uniform(z1, z2, z3, z4);
        float u1 = taus_uniform(z1, z2, z3, z4);
        if (u0 < 1e-7f) u0 = 1e-7f;
        float r     = sqrtf(-2.0f * logf(u0));
        float theta = TWO_PI * u1;
        emit<CHECKSUM>(output, idx * 2,     r * sinf(theta), acc);
        emit<CHECKSUM>(output, idx * 2 + 1, r * cosf(theta), acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

// ----------------------------------------------------------------------------
//  3) zgauss -- Marsaglia polar using a hexagonal rejection region
//     u^2 + v^2 - u*v < 3/4 instead of the usual circular u^2 + v^2 < 1.
//
//  The hexagonal region packs tighter into the unit square, so the
//  acceptance rate is higher (~0.83 vs ~0.785 for the circular polar
//  method), and the rejection boundary is simpler to evaluate.  The
//  mapping to the Gaussian uses a hexagonal polar transform with the
//  ln(4/3) correction constant.
//
//  Like the polar method, this contains a do-while loop so it suffers
//  from warp divergence on GPU -- included here for fair comparison.
//
//  Each accepted point yields TWO samples, exactly as in the CPU reference
//  zgauss_cpu.cpp (returned value + spare), so the kernel is directly
//  comparable with Box-Muller and zgauss8:
//
//      wi = 0 -> (X, Y) = ( v,      (2u - v)/sqrt(3)) * s
//      wi = 1 -> (X, Y) = (-v,      (2u - v)/sqrt(3)) * s
//      wi = 2 -> (X, Y) = ( u - v, (-u - v)/sqrt(3)) * s
//
//  Both members of the pair matter: a sign-only or one-component rule would
//  confine the pair to a wedge of the plane, which the 2-D pair check in
//  validate_pairs() detects (see the octagonal kernel for the analogous
//  |X| >= |Y| failure mode).
// ----------------------------------------------------------------------------
template <bool CHECKSUM>
__global__ void kernel_zgauss(float* __restrict__ output, int n_pairs,
                              float* __restrict__ checksum) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 3u, z1, z2, z3, z4);

    const float LN43       = 0.28768207245178085f;   // ln(4/3)
    const float R_SQRT3_INV = 0.57735026918962576f;  // 1/sqrt(3)

    float acc = 0.0f;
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

        // Same fast-math hazard as the octagonal kernel: the rejection test
        // gives s < 3/4, hence log(s) + LN43 < 0 in exact arithmetic, but the
        // __logf intrinsic can round that sum to >= 0 for s within ~1 ulp of
        // 0.75; the radicand then goes negative and sqrtf() returns NaN.
        // Clamping to 0 is exact at the boundary (the true prefactor also
        // tends to 0 as s -> 3/4).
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
        emit<CHECKSUM>(output, idx * 2,     x, acc);
        emit<CHECKSUM>(output, idx * 2 + 1, y, acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

// ----------------------------------------------------------------------------
//  4) zgauss8 -- octagonal variant of the polar method (ZGauss8).
//
//  Uses the same Hybrid Tausworthe uniform PRNG and the same proposal-
//  rejection structure as kernel_zgauss above, but the proposal region is
//  a regular octagon tiled by 4 rhombi, packed into 4 unit squares in
//  (u, v) coordinates.  See zgauss.tex Sec. XX for the geometry.
//
//  Constants:
//    OCT_BOUND = 1/R^2 = cos^2(pi/8) = (2 + sqrt(2))/4  ~ 0.8535533906
//                (acceptance threshold; NOT 2 - sqrt(2), which is 0.5858)
//    OCT_LOG   = -log(OCT_BOUND) = log(4 - 2 sqrt(2))   ~ 0.1583471838
//                (Jacobian correction)
//    R_SQRT2   = sqrt(2)  ~ 1.4142135624
//    R_SQRT2_2 = sqrt(2)/2  ~ 0.7071067812
//
//  Output mapping (4-way, branch-free):
//  The 4 way-cases of the reference CPU code assign (X, Y) as
//      wi = 0 -> (X, Y) = ( b,  a)
//      wi = 1 -> (X, Y) = (-b,  a)
//      wi = 2 -> (X, Y) = ( a,  b)
//      wi = 3 -> (X, Y) = ( a, -b)
//  Both the ORDER (a first vs b first) and the SIGN of b matter: the four
//  cases cover the eight 45-degree sectors of the (X, Y) plane exactly
//  once each, so the emitted pair is a genuinely independent 2-D standard
//  normal.  Collapsing this to a sign-only rule ("always (a, +-b)") is
//  NOT a free reorder -- it drops the wi = 0 / wi = 1 cases, leaves the
//  pair confined to |X| >= |Y| with probability 1, and puts a
//  sqrt(2)-scaled correlation on (X^2, Y^2).
//
//  Branch-free form:
//      bsign = 1 - 2*(wi & 1)      -> +1 for even wi, -1 for odd wi
//      bs    = b * bsign
//      hi    = (wi >> 1) != 0      -> 0 for wi in {0,1}, 1 for wi in {2,3}
//      X = hi ? a : bs ;  Y = hi ? bs : a
// ----------------------------------------------------------------------------
template <bool CHECKSUM>
__global__ void kernel_zgauss8(float* __restrict__ output, int n_pairs,
                               float* __restrict__ checksum) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 4u, z1, z2, z3, z4);

    const float OCT_BOUND = 0.8535533905932737f;      // (2+sqrt(2))/4 = cos^2(pi/8)
    const float OCT_LOG   = 0.15834718382037496f;     // -log((2+sqrt(2))/4)
    const float R_SQRT2   = 1.4142135623730951f;      // sqrt(2)
    const float R_SQRT2_2 = 0.7071067811865476f;      // sqrt(2)/2

    float acc = 0.0f;
    for (int idx = tid; idx < n_pairs; idx += total) {
        float u, v, w, s;
        do {
            w = taus_uniform(z1, z2, z3, z4) * 4.0f;
            v = taus_uniform(z1, z2, z3, z4);
            // (int) cast of a non-negative float < 2^31 is the same as
            // floor() and saves a library call.
            u = w - (float)(int)w;
            // Branch-free reflection: subtract 1 iff u+v > 1
            float adj = (u + v > 1.0f) ? 1.0f : 0.0f;
            u -= adj;
            v -= adj;
            s = u * u + v * v + R_SQRT2 * u * v;
        } while (s >= OCT_BOUND || s == 0.0f);

        // The rejection test guarantees s < OCT_BOUND, hence
        // log(s) + OCT_LOG < 0 in exact arithmetic.  Under -use_fast_math
        // logf() is the __logf intrinsic, whose error can push
        // logf(s) + OCT_LOG to >= 0 for s within ~1 ulp of OCT_BOUND; the
        // radicand then goes negative and sqrtf() returns NaN (observed at
        // ~1 pair in 4e6).  Clamping to 0 is exact at the boundary -- the
        // true prefactor also tends to 0 as s -> OCT_BOUND -- so it costs
        // one FMNMX and removes the NaN without touching the distribution.
        float rad = -2.0f * (logf(s) + OCT_LOG) / s;
        s = sqrtf(fmaxf(rad, 0.0f));

        float a = (u + v * R_SQRT2_2) * s;
        float b = v * R_SQRT2_2 * s;
        int   wi = (int)w;
        // 4-way output mapping (see the header comment): bsign flips the
        // sign of b for odd wi, hi selects whether a or b is written first.
        const float bsign = 1.0f - 2.0f * (float)(wi & 1);
        const float bs    = b * bsign;
        const bool  hi    = (wi >> 1) != 0;
        emit<CHECKSUM>(output, idx * 2,     hi ? a  : bs, acc);
        emit<CHECKSUM>(output, idx * 2 + 1, hi ? bs : a,  acc);
    }
    if (CHECKSUM) checksum[tid] = acc;
}

// ----------------------------------------------------------------------------
//  4b) zgauss8_branch -- same octagonal geometry and the SAME 4-way output
//  mapping as kernel_zgauss8, but the sign of b and the a/b ordering are
//  applied by direct conditional stores to output rather than by
//  materialising a float sign and computing two selects.  This lets nvcc
//  lower the tests to predicated stores.
//
//  Two things to compare here vs kernel_zgauss8:
//    (i)   the arithmetic form  bsign = 1 - 2*(wi&1) ; bs = b*bsign ;
//          hi ? a : bs / hi ? bs : a
//    (ii)  the direct conditional stores below
//  Both emit exactly the same (X, Y) per wi; only the SASS differs.
// ----------------------------------------------------------------------------
template <bool CHECKSUM>
__global__ void kernel_zgauss8_branch(float* __restrict__ output, int n_pairs,
                                      float* __restrict__ checksum) {
    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;

    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)tid, 5u, z1, z2, z3, z4);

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

        // Same non-negative clamp as kernel_zgauss8 (see the note there).
        float rad = -2.0f * (logf(s) + OCT_LOG) / s;
        s = sqrtf(fmaxf(rad, 0.0f));

        float a = (u + v * R_SQRT2_2) * s;
        float b = v * R_SQRT2_2 * s;
        int   wi = (int)w;
        // Same 4-way mapping as kernel_zgauss8, written as explicit
        // conditional stores instead of float-sign arithmetic.
        const bool neg = (wi & 1) != 0;
        const bool hi  = (wi >> 1) != 0;
        // Keep the conditional-store structure: this variant exists precisely
        // to contrast predicated stores with the arithmetic select form used
        // by kernel_zgauss8 above.  Collapsing it to two selects would make
        // the two kernels identical and destroy the comparison.
        if (hi) {
            emit<CHECKSUM>(output, idx * 2,     a, acc);
            emit<CHECKSUM>(output, idx * 2 + 1, neg ? -b : b, acc);
        } else {
            emit<CHECKSUM>(output, idx * 2,     neg ? -b : b, acc);
            emit<CHECKSUM>(output, idx * 2 + 1, a, acc);
        }
    }
    if (CHECKSUM) checksum[tid] = acc;
}

// ----------------------------------------------------------------------------
//  5) Wallace -- per-block shared-memory pool, Walsh-Hadamard 4x4 refill
//
//  Layout per block:
//    - 256 threads
//    - 1024-float shared pool (4 KB)
//    - Init: each thread fills 4 pool slots via Box-Muller
//    - Output: each thread reads 4 pool slots and writes to global memory
//    - Refill (between rounds): 4x4 Hadamard on each pool block + chi2 corr
//
//  No shared-memory bank conflicts because each Hadamard transform touches
//  four consecutive banks, and the chi2 correction / init / output strides
//  by WAL_THREADS = 256 (== number of banks) so threads don't collide.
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

template <bool CHECKSUM>
__global__ void kernel_wallace(float* __restrict__ output,
                               int n_per_block, unsigned base_seed,
                               float* __restrict__ checksum) {
    __shared__ float pool[WAL_POOL];
    __shared__ float red[WAL_THREADS / 32];
    const int tid = threadIdx.x;

    // Per-thread Tausworthe state -- CRITICAL: threads in the same block must
    // NOT share state, otherwise all of them generate the same sequence and
    // the pool ends up with repeated values, destroying the Gaussian fit.
    // tid is the BLOCK-LOCAL index here, so the block index must be folded in
    // or every block would seed the same streams.
    unsigned z1, z2, z3, z4;
    taus_seed((unsigned)(blockIdx.x * blockDim.x + threadIdx.x), base_seed,
              z1, z2, z3, z4);

    // ---------- Init pool ----------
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

    // ---------- chi2 correction ----------
    // The pool transform is orthogonal, so sum(pool^2) is EXACTLY preserved
    // for the whole life of the block: whatever the 1024-sample initialisation
    // drew (relative sd ~ sqrt(2/1024) = 4.4%) stays forever.  A single global
    // constant cannot remove that per-block scale mixture -- measured over 8
    // pool seeds, the global constant 1.0043 gave chi-square mean 70.0 (max
    // 134.0) against a df=21 critical value of 32.7.
    //
    // GPU Gems 3 Listing 37-7 therefore takes a per-(block, loop) chi2
    // correction ARRAY.  Because the transform is exactly norm preserving, the
    // correction is constant across rounds, so one block-wide reduction at
    // init is enough:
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

    // ---------- Transform + output ----------
    const int   rounds     = n_per_block / WAL_POOL;
    const long  out_offset = (long)blockIdx.x * n_per_block;

    // Address permutation (GPU Gems 3 Listing 37-6).  TWO things matter:
    //
    //  (i)  The LCG advances once PER ELEMENT, not once per block:
    //         s = (s*A+B) & (M-1); block_j = pool[s*4 + j];
    //       so the four values a thread transforms come from four different
    //       pool positions.  Reading the four contiguous slots of one block
    //       (the earlier implementation) never mixes elements across groups
    //       of four, and with an even pass count the round-to-round map
    //       degenerates to a pure signed permutation because
    //       H^2 = -(swap 0<->1, 2<->3): the pool's multiset of |values| is
    //       frozen.  Measured chi-square mean over 8 seeds: 117.4 (block
    //       granularity) vs 21.98 (element granularity + per-block chi2).
    //
    //  (ii) The scatter is strided, pool[tid + NT*j], which also breaks the
    //       alignment of the groups of four between passes.
    //
    // For each fixed j the map tid -> s_j(tid) is a bijection on [0, M), so
    // every pool value is still read exactly once per pass, as the chapter
    // requires.  s is reset at the start of each pass, as in Listing 37-6.
    const unsigned lcg_a    = 241u;
    const unsigned lcg_c    = 59u;
    const unsigned lcg_mask = (unsigned)WAL_THREADS - 1u;

    float acc = 0.0f;
    for (int round = 0; round < rounds; ++round) {
        for (int pass = 0; pass < WAL_PASSES; ++pass) {
            unsigned s = ((unsigned)tid + (unsigned)blockIdx.x * 37u) & lcg_mask;
            float blk[WAL_BLOCK];
            #pragma unroll
            for (int j = 0; j < WAL_BLOCK; ++j) {
                s = (s * lcg_a + lcg_c) & lcg_mask;
                blk[j] = pool[(int)s * WAL_BLOCK + j];
            }
            __syncthreads();   // every value read before any value is written
            wal_hadamard4(blk);
            #pragma unroll
            for (int j = 0; j < WAL_BLOCK; ++j)
                pool[tid + j * WAL_THREADS] = blk[j];
            __syncthreads();   // every value written before the next read
        }

        // Output: each thread writes 4 entries, chi2 scale applied here.
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * WAL_THREADS;
            emit<CHECKSUM>(output, out_offset + (long)round * WAL_POOL + i,
                           chi2_corr * pool[i], acc);
        }
        __syncthreads();
    }
    if (CHECKSUM) checksum[blockIdx.x * WAL_THREADS + tid] = acc;
}

// ============================================================================
//                       H O S T   V A L I D A T I O N
// ============================================================================

struct GaussStats {
    long   count;
    double mean;
    double stddev;
    double skewness;
    double excess_kurt;
    double minv, maxv;
};

static GaussStats compute_stats(const std::vector<float>& xs) {
    GaussStats s{};
    s.count = (long)xs.size();
    if (s.count < 2) return s;

    double sum = 0.0;
    s.minv = s.maxv = xs[0];
    for (float v : xs) {
        sum += v;
        if (v < s.minv) s.minv = v;
        if (v > s.maxv) s.maxv = v;
    }
    s.mean = sum / s.count;

    double ss = 0.0;
    for (float v : xs) {
        double d = v - s.mean;
        ss += d * d;
    }
    s.stddev = std::sqrt(ss / (s.count - 1));

    double m3 = 0.0, m4 = 0.0;
    for (float v : xs) {
        double d  = (v - s.mean) / s.stddev;
        double d2 = d * d;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    s.skewness    = m3 / s.count;
    s.excess_kurt = m4 / s.count - 3.0;
    return s;
}

static double normal_cdf(double x) {
    return 0.5 * std::erfc(-x * 0.70710678118654752440);
}

static double ks_statistic(std::vector<float> xs) {
    std::sort(xs.begin(), xs.end());
    const long n = (long)xs.size();
    double d = 0.0;
    for (long i = 0; i < n; ++i) {
        const double Fi       = normal_cdf(xs[i]);
        const double emp_next = (double)(i + 1) / n;
        const double emp_prev = (double) i       / n;
        const double diff1    = std::fabs(emp_next - Fi);
        const double diff2    = std::fabs(Fi - emp_prev);
        if (diff1 > d) d = diff1;
        if (diff2 > d) d = diff2;
    }
    return d;
}

static double chi2_statistic(const std::vector<float>& xs, int bins, double range) {
    std::vector<long> counts(bins, 0);
    long low_tail = 0, high_tail = 0;
    const double binW = 2.0 * range / bins;
    const long   n    = (long)xs.size();

    for (float v : xs) {
        if      (v < -range) { low_tail++;  }
        else if (v >=  range) { high_tail++; }
        else {
            int b = (int)((v + range) / binW);
            if (b < 0)     b = 0;
            if (b >= bins) b = bins - 1;
            counts[b]++;
        }
    }

    double chi2 = 0.0;
    for (int i = 0; i < bins; ++i) {
        const double lo = -range + i * binW;
        const double hi = lo + binW;
        const double expected = (normal_cdf(hi) - normal_cdf(lo)) * n;
        if (expected > 0.0) {
            const double diff = counts[i] - expected;
            chi2 += diff * diff / expected;
        }
    }
    auto add_tail = [&](long observed, double p) {
        const double expected = p * n;
        if (expected > 0.0) {
            const double diff = observed - expected;
            chi2 += diff * diff / expected;
        }
    };
    add_tail(low_tail,  normal_cdf(-range));
    add_tail(high_tail, 1.0 - normal_cdf(range));
    return chi2;
}

static bool validate_gpu(const char* name, const std::vector<float>& samples) {
    GaussStats s   = compute_stats(samples);
    double     ks  = ks_statistic(samples);
    double     chi = chi2_statistic(samples, 20, 4.0);

    // 20 bins over [-4,4] plus two explicit tail bins = 22 categories, and the
    // total count is fixed at N, so df = 22 - 1 = 21 (the theoretical N(0,1)
    // CDF is used, so no parameters are estimated).  chi2(21) 95% = 32.671.
    const double CHI2_CRIT = 32.671;

    const double tol_mean = 0.020, tol_stddev = 0.020, tol_skew = 0.050, tol_kurt = 0.100;
    const bool ok_mean   = std::fabs(s.mean)         < tol_mean;
    const bool ok_stddev = std::fabs(s.stddev - 1.0) < tol_stddev;
    const bool ok_skew   = std::fabs(s.skewness)     < tol_skew;
    const bool ok_kurt   = std::fabs(s.excess_kurt)  < tol_kurt;
    const bool ok_chi    = chi < CHI2_CRIT;
    // The chi-square test is part of the verdict: it is the only one of these
    // statistics that detects a scale mixture or a duplicated pool, both of
    // which leave the first four moments intact.
    const bool pass = ok_mean && ok_stddev && ok_skew && ok_kurt && ok_chi;

    std::printf("\n================ %s ================\n", name);
    std::printf("  sample size (N)              : %ld\n",         s.count);
    std::printf("  mean                         : %+.5f   [%s]  (target  0.00000)\n",
                s.mean, ok_mean ? "ok" : "!!");
    std::printf("  standard deviation           :  %.5f   [%s]  (target  1.00000)\n",
                s.stddev, ok_stddev ? "ok" : "!!");
    std::printf("  skewness                     : %+.5f   [%s]  (target  0.00000)\n",
                s.skewness, ok_skew ? "ok" : "!!");
    std::printf("  excess kurtosis              : %+.5f   [%s]  (target  0.00000)\n",
                s.excess_kurt, ok_kurt ? "ok" : "!!");
    std::printf("  min / max                    :  %.3f / %.3f\n", s.minv, s.maxv);
    std::printf("  Kolmogorov-Smirnov statistic :  %.5f         (~ 1.36/sqrt(N) ~= 0.00304)\n", ks);
    std::printf("  chi-square (20 bins + tails) :  %.2f          (df = 21, 95%% critical = 32.7)  [%s]\n",
                chi, ok_chi ? "ok" : "!!");
    std::printf("  ----> %s\n", pass ? "PASS: looks like N(0, 1)" : "FAIL: outside tolerances");
    return pass;
}

// ============================================================================
//  2-D pair validation (milestone A6)
//  A generator that emits (X, Y) pairs must produce pairs that are JOINTLY
//  standard normal, not merely two marginally-normal streams.  A sign-only
//  output rule passes every marginal test above while confining every pair to
//  |X| >= |Y|.
//
//  The bands are 4 sigma, computed from the number of pairs actually present,
//  so the check is valid at any sample size.  (The strict A1 window --
//  0.125 +- 0.001 and [0.499, 0.501] -- is the same test at 4e6 pairs.)
// ============================================================================
static bool validate_pairs(const char* name, const std::vector<float>& buf) {
    const long n = (long)buf.size() / 2;
    if (n < 1000) return true;
    const double TWO_PI = 6.283185307179586476925286766559;

    long absX_ge_absY = 0;
    long sector[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double mx2 = 0, my2 = 0, mx2y2 = 0, m2x2 = 0, m2y2 = 0;

    for (long i = 0; i < n; ++i) {
        const double X = buf[2 * i], Y = buf[2 * i + 1];
        if (std::fabs(X) >= std::fabs(Y)) ++absX_ge_absY;
        double th = std::atan2(Y, X);
        if (th < 0.0) th += TWO_PI;
        int k = (int)(th / (TWO_PI / 8.0));
        if (k < 0) k = 0;
        if (k > 7) k = 7;
        ++sector[k];
        const double x2 = X * X, y2 = Y * Y;
        mx2 += x2; my2 += y2; mx2y2 += x2 * y2;
        m2x2 += x2 * x2; m2y2 += y2 * y2;
    }

    const double dn   = (double)n;
    const double p    = (double)absX_ge_absY / dn;
    const double a    = mx2 / dn, b = my2 / dn;
    const double corr = (mx2y2 / dn - a * b) /
                        std::sqrt((m2x2 / dn - a * a) * (m2y2 / dn - b * b));

    const double tol_p   = 4.0 * 0.5 / std::sqrt(dn);
    const double tol_sec = 4.0 * std::sqrt(0.125 * 0.875 / dn);
    const double tol_c   = 4.0 / std::sqrt(dn);

    const bool ok_p    = std::fabs(p - 0.5) <= tol_p;
    const bool ok_corr = std::fabs(corr) <= tol_c;
    bool ok_sec = true;
    for (int k = 0; k < 8; ++k) {
        if (std::fabs((double)sector[k] / dn - 0.125) > tol_sec) ok_sec = false;
    }
    const bool ok = ok_p && ok_corr && ok_sec;

    std::printf("  2-D pair check (%ld pairs, 4-sigma bands):\n", n);
    std::printf("    P(|X| >= |Y|)  : %.5f   [%s]  (0.5 +- %.5f)\n",
                p, ok_p ? "ok" : "!!", tol_p);
    std::printf("    corr(X^2, Y^2) : %+.6f  [%s]  (|.| <= %.6f)\n",
                corr, ok_corr ? "ok" : "!!", tol_c);
    std::printf("    45-degree sectors (0.125 +- %.5f):", tol_sec);
    for (int k = 0; k < 8; ++k) std::printf(" %.4f", (double)sector[k] / dn);
    std::printf("  [%s]\n", ok_sec ? "ok" : "!!");
    std::printf("    ----> pair check %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
//                       H O S T   B E N C H M A R K
// ============================================================================
//  Milestone C3.  Two methodological points, both forced by measurement:
//
//  (1) INTERLEAVING.  The old harness timed "5 trials of A, then 5 of B, ...".
//      On this laptop GPU that produced a 2.6x gap between zgauss8 (0.049
//      ns/sample) and the arithmetically identical zgauss8_branch (0.019) in
//      one run and 0.019 vs 0.019 in the next -- a gap no code difference can
//      explain, i.e. the block-sequential order was measuring clock drift, not
//      the kernels.  Sweeping round-robin over the algorithms means a
//      throttling event hits every algorithm in the same trial, so the medians
//      stay comparable.
//
//  (2) SPREAD.  A median alone hides how much of a number is noise, so min,
//      max and (max-min)/median are reported next to it.
//
//  Locking the SM clock (nvidia-smi -lgc) needs administrator rights on
//  Windows and was refused here, so it is NOT done.  Instead the sweep is
//  bracketed by a fixed reference kernel timed before and after: if the two
//  timings disagree the run is flagged, because the numbers are then only
//  comparable within the sweep, not against other runs.
// ============================================================================
struct KernelSpec {
    std::string name;
    // chunk = samples produced per launch, launches = number of launches
    std::function<void(long long chunk, int launches, bool checksum)> run;
    // samples actually produced by that (chunk, launches) pair
    std::function<long long(long long chunk, int launches)> produced;
};

struct Timing {
    double median_ms;
    double min_ms;
    double max_ms;
    double median_ns;   // per output sample
};

static void time_one(const std::function<void()>& launch, double& ms_out) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms_out = ms;
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}

static Timing summarise(std::vector<double> ms, long long actual_n) {
    std::sort(ms.begin(), ms.end());
    Timing t{};
    t.median_ms = ms[ms.size() / 2];
    t.min_ms    = ms.front();
    t.max_ms    = ms.back();
    t.median_ns = t.median_ms * 1.0e6 / (double)actual_n;
    return t;
}

// Round-robin over the specs: trial t runs every kernel once, so drift is
// shared instead of being charged to whichever kernel happened to be last.
static std::vector<Timing> sweep(const std::vector<KernelSpec>& specs,
                                 long long chunk, int launches,
                                 bool checksum, int trials) {
    const size_t nk = specs.size();
    std::vector<std::vector<double>> ms(nk);
    for (int t = 0; t < trials; ++t) {
        for (size_t k = 0; k < nk; ++k) {
            double m = 0.0;
            time_one([&]() { specs[k].run(chunk, launches, checksum); }, m);
            ms[k].push_back(m);
        }
    }
    std::vector<Timing> out(nk);
    for (size_t k = 0; k < nk; ++k)
        out[k] = summarise(ms[k], specs[k].produced(chunk, launches));
    return out;
}

// ============================================================================
//                                  M A I N
// ============================================================================
int main(int argc, char** argv) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);
    std::printf("  %d SMs, compute capability %d.%d, %zu MiB VRAM\n",
                prop.multiProcessorCount,
                prop.major, prop.minor,
                prop.totalGlobalMem / (1024 * 1024));

    const long N_VALID = 200000;
    const long long N_BENCH = 10000000000LL;   // 10^10 calls per trial
    // Milestone C3: >= 10 interleaved trials.  Five block-sequential trials
    // were not enough -- see the note above the sweep harness.
    const int  N_TRIALS = 15;
    const int  N_SCAN_TRIALS = 5;   // N scan is a shape check, not a headline

    const int THREADS = 256;
    const int BLOCKS  = 256;              // ~10x SM count to keep all SMs busy
    int pair_failures = 0;
    int stat_failures = 0;

    // cudaDeviceProp::clockRate was removed from newer CUDA headers.
    int sm_clock_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_clock_khz, cudaDevAttrClockRate, 0));

    // RTX 4060 has ~8 GB VRAM; allocating N_BENCH * 4 bytes (40 GB) is
    // impossible, so we process the benchmark in chunks.  Each chunk
    // produces CHUNK floats (~1.5 GB); the kernel wraps via grid-stride
    // loop and writes to the same buffer, which fits in cache and so
    // does not cap throughput.  The reported ns/call is total wall
    // time / N_BENCH so the chunking is invisible to the headline metric.
    const long long CHUNK = 400000000LL;  // 1.6 GB per launch
    const int  LAUNCHES = (int)(N_BENCH / CHUNK);
    float* d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_output, CHUNK * sizeof(float)));

    // ============ VALIDATION ============
    std::printf("\n############  GPU GAUSSIAN RANDOMNESS VALIDATION  (N = %ld)  ############\n",
                N_VALID);

    std::vector<float> h_samples(N_VALID);

    // Marsaglia -- emits 2 samples per accepted point, so n_pairs = N_VALID / 2
    {
        const int n_pairs = (int)(N_VALID / 2);
        kernel_marsaglia<false><<<BLOCKS, THREADS>>>(d_output, n_pairs, nullptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_samples.data(), d_output,
                              N_VALID * sizeof(float), cudaMemcpyDeviceToHost));
        if (!validate_gpu("Marsaglia (polar) on GPU", h_samples)) stat_failures++;
        if (!validate_pairs("marsaglia", h_samples)) pair_failures++;
    }

    // Box-Muller
    kernel_box_muller<false><<<BLOCKS, THREADS>>>(d_output, (int)N_VALID, nullptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_samples.data(), d_output,
                          N_VALID * sizeof(float), cudaMemcpyDeviceToHost));
    if (!validate_gpu("Box-Muller on GPU", h_samples)) stat_failures++;

    // zgauss (hexagonal Marsaglia polar) -- 2 samples per accepted point
    {
        const int n_pairs = (int)(N_VALID / 2);
        kernel_zgauss<false><<<BLOCKS, THREADS>>>(d_output, n_pairs, nullptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_samples.data(), d_output,
                              N_VALID * sizeof(float), cudaMemcpyDeviceToHost));
        if (!validate_gpu("zgauss (hexagonal polar) on GPU", h_samples)) stat_failures++;
        if (!validate_pairs("zgauss", h_samples)) pair_failures++;
    }

    // zgauss8 (octagonal Marsaglia polar) -- two samples per thread
    {
        // n_pairs = N_VALID / 2 (rounded down).  Each thread writes 2 samples.
        const int n_pairs = (int)(N_VALID / 2);
        kernel_zgauss8<false><<<BLOCKS, THREADS>>>(d_output, n_pairs, nullptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        // Copy N_VALID samples (n_pairs * 2 == N_VALID).
        CUDA_CHECK(cudaMemcpy(h_samples.data(), d_output,
                              N_VALID * sizeof(float), cudaMemcpyDeviceToHost));
        if (!validate_gpu("zgauss8 (octagonal polar) on GPU", h_samples)) stat_failures++;
        if (!validate_pairs("zgauss8", h_samples)) pair_failures++;
    }

    // zgauss8_branch -- identical statistics to zgauss8 above, just a
    // different sign-bit implementation.  Validated to make sure the
    // branch form did not accidentally introduce a bias.
    {
        const int n_pairs = (int)(N_VALID / 2);
        kernel_zgauss8_branch<false><<<BLOCKS, THREADS>>>(d_output, n_pairs, nullptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_samples.data(), d_output,
                              N_VALID * sizeof(float), cudaMemcpyDeviceToHost));
        if (!validate_gpu("zgauss8_branch (explicit if/else sign) on GPU", h_samples)) stat_failures++;
        if (!validate_pairs("zgauss8_branch", h_samples)) pair_failures++;
    }

    // Wallace
    {
        // Pick enough blocks so the workload fills the GPU; each block does
        // at least a few pool refills so the per-block init cost amortises.
        const int n_blocks     = std::max(8, BLOCKS);     // at least 8 blocks
        const int n_per_block  = ((int)N_VALID + n_blocks - 1) / n_blocks;
        const int n_per_round  = ((n_per_block + WAL_POOL - 1) / WAL_POOL) * WAL_POOL;
        const long actual      = (long)n_blocks * n_per_round;
        char name_buf[128];
        std::snprintf(name_buf, sizeof(name_buf),
                      "Wallace (Walsh-Hadamard) on GPU  [%d blocks x %d = %ld]",
                      n_blocks, n_per_round, actual);

        kernel_wallace<false><<<n_blocks, WAL_THREADS>>>(d_output, n_per_round, 20260704u, nullptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_samples.data(), d_output,
                              N_VALID * sizeof(float), cudaMemcpyDeviceToHost));
        if (!validate_gpu(name_buf, h_samples)) stat_failures++;
    }


    // ============ BENCHMARK ============
    std::printf("\n\n############  GPU PERFORMANCE BENCHMARK  (N = %lld)  ############\n",
                N_BENCH);
    std::printf("  SM clock reported by cudaDevAttrClockRate: %d MHz "
                "(nvidia-smi max 3105 MHz)\n", sm_clock_khz / 1000);
    std::printf("  lock with lock_clock.bat: nvidia-smi -lgc 2400,2400 "
                "(needs administrator)\n");
    std::printf("  %d INTERLEAVED trials per mode: each trial runs every kernel\n"
                "  once, round-robin, so clock drift is shared rather than charged\n"
                "  to whichever kernel happened to be timed last\n", N_TRIALS);
    std::printf("  chunked into %d launches of %lld samples each (1.6 GB buffer)\n",
                LAUNCHES, CHUNK);

    // One float per thread is all the checksum mode writes.
    float* d_cksum = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cksum,
                          (size_t)(BLOCKS * THREADS + WAL_THREADS * 4096) * sizeof(float)));

    // Wallace cannot honour an arbitrary chunk exactly: it emits whole pools of
    // WAL_POOL values per block, so the produced count is rounded up.  The
    // benchmark divides by the real count, not the requested one.
    auto wal_geometry = [](long long chunk) {
        const int n_per_round_per_launch = WAL_POOL * 256;
        const int n_blocks_per_launch =
            std::max(1, (int)((chunk + n_per_round_per_launch - 1) / n_per_round_per_launch));
        return std::make_pair(n_blocks_per_launch, n_per_round_per_launch);
    };

    std::vector<KernelSpec> specs = {
        { "Marsaglia (polar) on GPU",
          [&](long long chunk, int launches, bool cksum) {
              for (int l = 0; l < launches; ++l) {
                  if (cksum) kernel_marsaglia<true ><<<BLOCKS, THREADS>>>(d_output, (int)(chunk / 2), d_cksum);
                  else      kernel_marsaglia<false><<<BLOCKS, THREADS>>>(d_output, (int)(chunk / 2), nullptr);
              }
          },
          [](long long chunk, int launches) { return (long long)launches * chunk; } },

        { "Box-Muller on GPU",
          [&](long long chunk, int launches, bool cksum) {
              for (int l = 0; l < launches; ++l) {
                  if (cksum) kernel_box_muller<true ><<<BLOCKS, THREADS>>>(d_output, (int)chunk, d_cksum);
                  else      kernel_box_muller<false><<<BLOCKS, THREADS>>>(d_output, (int)chunk, nullptr);
              }
          },
          [](long long chunk, int launches) { return (long long)launches * chunk; } },

        { "zgauss (hexagonal polar) on GPU",
          [&](long long chunk, int launches, bool cksum) {
              for (int l = 0; l < launches; ++l) {
                  if (cksum) kernel_zgauss<true ><<<BLOCKS, THREADS>>>(d_output, (int)(chunk / 2), d_cksum);
                  else      kernel_zgauss<false><<<BLOCKS, THREADS>>>(d_output, (int)(chunk / 2), nullptr);
              }
          },
          [](long long chunk, int launches) { return (long long)launches * chunk; } },

        { "zgauss8 (octagonal polar) on GPU",
          [&](long long chunk, int launches, bool cksum) {
              for (int l = 0; l < launches; ++l) {
                  if (cksum) kernel_zgauss8<true ><<<BLOCKS, THREADS>>>(d_output, (int)(chunk / 2), d_cksum);
                  else      kernel_zgauss8<false><<<BLOCKS, THREADS>>>(d_output, (int)(chunk / 2), nullptr);
              }
          },
          [](long long chunk, int launches) { return (long long)launches * chunk; } },

        { "zgauss8_branch (explicit if/else sign) on GPU",
          [&](long long chunk, int launches, bool cksum) {
              for (int l = 0; l < launches; ++l) {
                  if (cksum) kernel_zgauss8_branch<true ><<<BLOCKS, THREADS>>>(d_output, (int)(chunk / 2), d_cksum);
                  else      kernel_zgauss8_branch<false><<<BLOCKS, THREADS>>>(d_output, (int)(chunk / 2), nullptr);
              }
          },
          [](long long chunk, int launches) { return (long long)launches * chunk; } },

        { "Wallace (Walsh-Hadamard) on GPU",
          [&](long long chunk, int launches, bool cksum) {
              const auto g = wal_geometry(chunk);
              for (int l = 0; l < launches; ++l) {
                  if (cksum) kernel_wallace<true ><<<g.first, WAL_THREADS>>>(
                                  d_output, g.second, 20260704u, d_cksum);
                  else      kernel_wallace<false><<<g.first, WAL_THREADS>>>(
                                  d_output, g.second, 20260704u, nullptr);
              }
          },
          [&](long long chunk, int launches) {
              const auto g = wal_geometry(chunk);
              return (long long)launches * g.first * g.second;
          } },
    };

    // Warm-up: let the clocks settle and the caches fill before any timing.
    for (auto& s : specs) s.run(CHUNK, LAUNCHES, false);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Clock-drift probe: the same kernel timed before and after the sweep.
    double probe_before = 0.0, probe_after = 0.0;
    time_one([&]() { specs[1].run(CHUNK, LAUNCHES, false); }, probe_before);

    const std::vector<Timing> full  = sweep(specs, CHUNK, LAUNCHES, false, N_TRIALS);
    const std::vector<Timing> cksum = sweep(specs, CHUNK, LAUNCHES, true,  N_TRIALS);

    time_one([&]() { specs[1].run(CHUNK, LAUNCHES, false); }, probe_after);
    const double drift = probe_after / probe_before;
    std::printf("\n  clock-drift probe (Box-Muller before vs after the sweep): "
                "%.1f ms -> %.1f ms  (ratio %.3f)  [%s]\n",
                probe_before, probe_after, drift,
                (drift > 0.95 && drift < 1.05) ? "stable"
                                               : "DRIFTED -- compare only within this run");

    // ---- main table ------------------------------------------------------
    double best = full[0].median_ns;
    for (auto& t : full) if (t.median_ns < best) best = t.median_ns;

    std::printf("\n  %-44s | %-38s | %-38s\n",
                "", "FULL (writes every sample)", "CHECKSUM (arith. only)");
    std::printf("  %-44s | %9s %9s %9s %8s | %9s %9s %9s\n",
                "Algorithm", "ns/samp", "min", "max", "rel.",
                "ns/samp", "min", "max");
    std::printf("  %-44s +-%9s-%9s-%9s-%8s-+-%9s-%9s-%9s-\n",
                "--------------------------------------------",
                "---------", "---------", "---------", "--------",
                "---------", "---------", "---------");
    for (size_t k = 0; k < specs.size(); ++k) {
        const Timing& f = full[k];
        const Timing& c = cksum[k];
        const double n  = (double)specs[k].produced(CHUNK, LAUNCHES);
        std::printf("  %-44s | %9.4f %9.4f %9.4f %7.2fx | %9.4f %9.4f %9.4f\n",
                    specs[k].name.c_str(),
                    f.median_ns, f.min_ms * 1e6 / n, f.max_ms * 1e6 / n,
                    f.median_ns / best,
                    c.median_ns, c.min_ms * 1e6 / n, c.max_ms * 1e6 / n);
    }
    std::printf("\n  store-share = (full - checksum) / full: the fraction of the measured\n"
                "  time that is store traffic rather than arithmetic.\n");
    std::printf("  %-44s  %11s\n", "Algorithm", "store share");
    for (size_t k = 0; k < specs.size(); ++k) {
        const double share = 1.0 - cksum[k].median_ns / full[k].median_ns;
        std::printf("  %-44s  %10.1f%%\n", specs[k].name.c_str(), 100.0 * share);
    }

    // ---- N scan ----------------------------------------------------------
    // A flat ns/sample across N means the kernel is arithmetic-bound; a rise
    // at small N means launch overhead / grid-stride tail is being measured.
    std::printf("\n\n############  N SCAN  (ns/sample, %d interleaved trials, full write)  ############\n",
                N_SCAN_TRIALS);
    const long long n_scan[] = { 1000000LL, 10000000LL, 100000000LL,
                                 1000000000LL, 10000000000LL };
    const int n_scan_count = (int)(sizeof(n_scan) / sizeof(n_scan[0]));

    std::printf("  %-44s", "Algorithm");
    for (int i = 0; i < n_scan_count; ++i) std::printf(" %10.0e", (double)n_scan[i]);
    std::printf("\n");
    std::vector<std::vector<double>> scan(specs.size(),
                                          std::vector<double>(n_scan_count, 0.0));
    for (size_t k = 0; k < specs.size(); ++k) {
        std::printf("  %-44s", specs[k].name.c_str());
        for (int i = 0; i < n_scan_count; ++i) {
            const long long N  = n_scan[i];
            const long long ck = std::min(N, CHUNK);
            const int launches = (int)(N / ck);
            const std::vector<Timing> r = sweep({ specs[k] }, ck, launches, false,
                                                N_SCAN_TRIALS);
            scan[k][i] = r[0].median_ns;
            std::printf(" %10.4f", r[0].median_ns);
        }
        std::printf("\n");
    }

    // ---- archive to CSV ---------------------------------------------------
    // The Discussion quotes fast-math and no-fast-math figures that used to
    // exist only in this program's stdout, so they could not be re-read
    // without re-running a 1e10-sample sweep.  Write them out here.  The tag
    // comes from argv[1] so the -use_fast_math build and the plain build do
    // not overwrite each other's file.
    const char* tag = (argc > 1) ? argv[1] : "fastmath";
    char csv_path[256];
    std::snprintf(csv_path, sizeof(csv_path), "data/bench_gpu_%s.csv", tag);
    std::FILE* cf = std::fopen(csv_path, "w");
    if (cf) {
        std::fprintf(cf, "tag,kernel,mode,ns_per_sample,min_ns_per_sample,"
                         "max_ns_per_sample,produced,trials,clock_drift\n");
        for (size_t k = 0; k < specs.size(); ++k) {
            const double n = (double)specs[k].produced(CHUNK, LAUNCHES);
            std::fprintf(cf, "%s,\"%s\",full,%.6f,%.6f,%.6f,%.0f,%d,%.4f\n",
                         tag, specs[k].name.c_str(),
                         full[k].median_ns,
                         full[k].min_ms * 1e6 / n, full[k].max_ms * 1e6 / n,
                         n, N_TRIALS, drift);
            std::fprintf(cf, "%s,\"%s\",checksum,%.6f,%.6f,%.6f,%.0f,%d,%.4f\n",
                         tag, specs[k].name.c_str(),
                         cksum[k].median_ns,
                         cksum[k].min_ms * 1e6 / n, cksum[k].max_ms * 1e6 / n,
                         n, N_TRIALS, drift);
        }
        std::fclose(cf);
        std::printf("\n  wrote %s\n", csv_path);
    } else {
        std::printf("\n  !! could not open %s for writing\n", csv_path);
    }

    std::snprintf(csv_path, sizeof(csv_path), "data/bench_gpu_nscan_%s.csv", tag);
    cf = std::fopen(csv_path, "w");
    if (cf) {
        std::fprintf(cf, "tag,kernel,N,ns_per_sample,trials\n");
        for (size_t k = 0; k < specs.size(); ++k)
            for (int i = 0; i < n_scan_count; ++i)
                std::fprintf(cf, "%s,\"%s\",%lld,%.6f,%d\n",
                             tag, specs[k].name.c_str(), n_scan[i], scan[k][i],
                             N_SCAN_TRIALS);
        std::fclose(cf);
        std::printf("  wrote %s\n", csv_path);
    }

    CUDA_CHECK(cudaFree(d_cksum));
    CUDA_CHECK(cudaFree(d_output));
    if (pair_failures > 0 || stat_failures > 0) {
        std::printf("\n!! %d marginal check(s) and %d pair check(s) FAILED\n",
                    stat_failures, pair_failures);
        return 1;
    }
    return 0;
}
