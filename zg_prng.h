// ============================================================================
//  zg_prng.h -- CPU-side uniform PRNG, identical in algorithm to the GPU one.
//
//  Milestone B4/C4.  The CPU generators used to draw from the C library
//  rand(), which on MSVC is a plain LCG with period 2^31 -- a much weaker
//  source than the GPU kernels' hybrid Tausworthe.  That made the CPU/GPU
//  comparison a comparison of two different uniform sources as much as of two
//  Gaussian transforms, and it capped the CPU reference's statistical
//  quality at rand()'s.
//
//  This header provides the SAME generator as the GPU kernels:
//
//      TausStep(z1, 13, 19, 12, 4294967294) ^   p1 = 2^31 - 1
//      TausStep(z2,  2, 25,  4, 4294967288) ^   p2 = 2^30 - 1
//      TausStep(z3,  3, 11, 17, 4294967280) ^   p3 = 2^28 - 1
//      LCGStep (z4, 1664525, 1013904223)        p4 = 2^32
//
//  scaled by 2^-32, giving a period of ~2^121 (GPU Gems 3 ch. 37, Listing
//  37-4).  Seeding uses the same splitmix64 packing as the CUDA taus_seed(),
//  so a (stream, counter) pair selects the same state on both sides.
//
//  NOTE on the two-field packing: the CUDA version originally used
//  `counter_a << 16 | counter_b`, which silently collides whenever counter_b
//  exceeds 16 bits.  Both sides now use `<< 32`.
// ============================================================================
#ifndef ZG_PRNG_H
#define ZG_PRNG_H

#include <cstdint>

namespace zgprng {

inline unsigned long long splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct HybridTaus {
    unsigned z1, z2, z3, z4;

    // Same seeding as the CUDA taus_seed(): the two counters occupy disjoint
    // 32-bit fields, and the three Tausworthe words must exceed 128.
    void seed(unsigned stream, unsigned counter = 0u) {
        unsigned long long h = splitmix64(((unsigned long long)counter << 32) | stream);
        z1 = (unsigned)(h & 0xFFFFFFFFULL);
        z2 = (unsigned)(h >> 32);
        h  = splitmix64(h);
        z3 = (unsigned)(h & 0xFFFFFFFFULL);
        z4 = (unsigned)(h >> 32);
        if (z1 < 128) z1 += 128;
        if (z2 < 128) z2 += 128;
        if (z3 < 128) z3 += 128;
    }

    static unsigned taus_step(unsigned& z, int S1, int S2, int S3, unsigned M) {
        const unsigned b = (((z << S1) ^ z) >> S2);
        return z = (((z & M) << S3) ^ b);
    }

    unsigned next_u32() {
        return taus_step(z1, 13, 19, 12, 4294967294u) ^
               taus_step(z2,  2, 25,  4, 4294967288u) ^
               taus_step(z3,  3, 11, 17, 4294967280u) ^
               (z4 = 1664525u * z4 + 1013904223u);
    }

    // Uniform in [0, 1).  The GPU version multiplies by 2.3283064365387e-10f
    // in single precision; this is the same 2^-32 scaling in double, so the
    // two differ only by float rounding.
    double uniform() { return 2.3283064365386963e-10 * (double)next_u32(); }
};

// Process-wide stream, so the generators can keep calling a free function.
inline HybridTaus& stream() {
    static HybridTaus s;
    static bool inited = false;
    if (!inited) { s.seed(20260704u, 0u); inited = true; }
    return s;
}

inline void seed_stream(unsigned stream_id, unsigned counter = 0u) {
    stream().seed(stream_id, counter);
}

// Uniform in [0, 1).
inline double uniform() { return stream().uniform(); }

// Uniform in (0, 1), for the two call sites that feed log(): a raw [0, 1)
// draw can be exactly 0.  Mirrors the GPU Box-Muller kernels, which clamp
// u0 to 1e-7 for the same reason.
inline double uniform_open() {
    double u = uniform();
    if (u < 1e-7) u = 1e-7;
    return u;
}

}  // namespace zgprng

#endif  // ZG_PRNG_H
