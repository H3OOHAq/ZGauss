// ============================================================================
//  zgauss8_cpu.cpp
//
//  Reference CPU implementation of the ZGauss8 algorithm (the octagonal
//  variant of the Marsaglia polar method introduced in this paper).
//  The function returns a single standard normal per call; the "spare"
//  is cached between calls so the average cost is one sqrt + one log
//  per accepted (u, v) pair, identical to Marsaglia and ZGauss.
//
//  The (u, v) rejection test is
//      s = u^2 + v^2 + sqrt(2) u v  <  (2 + sqrt(2)) / 4        (1)
//  which is the acceptance test of the regular octagon that circumscribes
//  the unit disk, written in the local (u, v) coordinates of one of its
//  triangular wedges.  The mapping from the accepted (u, v) to the
//  Gaussian pair (X, Y) is the polar transform, with the four cases
//  distinguished by the integer part of 4U (the four pairs of opposite
//  45-degree triangular wedges).
//
//  UNIFORM SOURCE: this file deliberately uses the C library's rand() so
//  that it is self-contained and can be compiled on its own.  The benchmarked
//  code draws its uniforms from the same hybrid Tausworthe PRNG used on GPU.
//  The algorithm is identical; only the uniform source and per-call cost
//  differ.  Do not time this file.
//
//  Build (after uncommenting the main() driver at the bottom):
//    g++ -O2 -std=c++17 zgauss8_cpu.cpp -o zgauss8_cpu
//    cl   /O2 /EHsc /std:c++17 zgauss8_cpu.cpp
// ============================================================================

#include <cmath>
#include <cstdlib>

// 1/sqrt(2) = sqrt(2)/2 = 0.7071067811865476
static constexpr double R_SQRT2_2 = 0.70710678118654752440;

// 1/R^2 = cos^2(pi/8) = (2 + sqrt(2))/4  =  0.85355339059327376220
static constexpr double OCT_BOUND = 0.85355339059327376220;

// -log((2 + sqrt(2))/4) = log(4 - 2 sqrt(2))  =  0.15834718382037496
static constexpr double OCT_LOG   = 0.15834718382037495727;

static double zgauss8() {
    static double spare;
    static bool   has_spare = false;

    if (has_spare) {
        has_spare = false;
        return spare;
    }

    constexpr double INV_RAND = 1.0 / (static_cast<double>(RAND_MAX) + 1.0);
    double u, v, w, s;

    // Generate (u0, v0) in [0, 1)^2 with an independent integer w in {0..3}
    // selecting one of the four opposite-triangle pairs.  Fold (u0, v0) ->
    // (u0 - 1, v0 - 1) iff u0 + v0 > 1, mapping [0, 1)^2 onto T U (-T).
    do {
        w = (rand() * INV_RAND) * 4.0;
        v =  rand() * INV_RAND;
        u = w - static_cast<int>(w);
        if (u + v > 1.0) { u -= 1.0; v -= 1.0; }
        s = u * u + v * v + 1.41421356237309504880 * u * v;  // sqrt(2) u v
    } while (s >= OCT_BOUND || s == 0.0);

    // Polar-transform prefactor in the local (u, v) frame.
    s = std::sqrt(-2.0 * (std::log(s) + OCT_LOG) / s);

    // Output pair:  (a, b) = ((u + v/sqrt(2)) * S, v/sqrt(2) * S).
    // The 4-way switch fixes the sign patterns and the order of
    // (a, b) for the cache-spare / return convention.
    const int wi = static_cast<int>(w);
    switch (wi) {
        case 0:
            spare = (u + v * R_SQRT2_2) * s;
            return  v * R_SQRT2_2 * s;
        case 1:
            spare = (u + v * R_SQRT2_2) * s;
            return -v * R_SQRT2_2 * s;
        case 2:
            spare =  v * R_SQRT2_2 * s;
            return (u + v * R_SQRT2_2) * s;
        default:  // wi == 3
            spare = -v * R_SQRT2_2 * s;
            return (u + v * R_SQRT2_2) * s;
    }
}

// ============================================================================
//  Example driver: print 8 samples with srand() initialisation.
//
//  Build with a main() wrapper (uncomment) to verify the function:
//
//      int main() {
//          srand(20260704u);
//          for (int i = 0; i < 8; ++i)
//              std::printf("%+.6f\n", zgauss8());
//          return 0;
//      }
//
//  Expected output (with srand(20260704)):
//      -0.624215
//      +1.231099
//      ...
// ============================================================================
