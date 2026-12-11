// Reference implementation of the ZGauss algorithm.
//
// UNIFORM SOURCE: this file deliberately uses the C library's rand() so
// that it is self-contained and can be compiled on its own.  The benchmarked
// code draws its uniforms from the same hybrid Tausworthe PRNG used on GPU.
// The algorithm is identical; only the uniform source and per-call cost
// differ.  Do not time this file.
//
// Build (after adding or uncommenting a main() driver):
//   g++ -O2 -std=c++17 zgauss_cpu.cpp -o zgauss_cpu
//   cl   /O2 /EHsc /std:c++17 zgauss_cpu.cpp

#include <cmath>
#include <cstdlib>

double zgauss() {
    static double spare;
    static bool   has_spare = false;

    if (has_spare) {
        has_spare = false;
        return spare;
    }

    // SQRT3_INV = 1/sqrt(3) = 0.5773502691896257645... derived from the
    // hexagon geometry: edges have length 2/sqrt(3) and are tangent to the
    // unit circle; the three rhombi share this side length, and 1/sqrt(3)
    // appears in the (x, y) coordinates of every rhombus map.
    constexpr double SQRT3_INV = 0.57735026918962576450;

    // LN43 = ln(4/3) = 0.2876820724517809... comes from the
    // hexagon-to-disk scaling: x^2 + y^2 = (4/3) * (u^2 + v^2 - uv), so
    // the polar prefactor is sqrt(-3/2 * (ln s + ln(4/3)) / s).
    constexpr double LN43 = 0.28768207245178092741;

    constexpr double INV_RAND = 1.0 / (static_cast<double>(RAND_MAX) + 1.0);
    double u, v, w, s;

    // Generate (u, v) uniformly in [0, 1)^2 together with an independent
    // uniform integer w in {0, 1, 2} selecting the rhombus.
    do {
        w = (rand() * INV_RAND) * 3.0;
        v =  rand() * INV_RAND;
        u = w - static_cast<int>(w);
        s = u * u + v * v - u * v;
    } while (s >= 0.75 || s == 0.0);   // 0.75 == 3/4

    // Polar-transform prefactor, in the local (u, v) coordinates.
    s = std::sqrt(-1.5 * (std::log(s) + LN43) / s);

    const int wi = static_cast<int>(w);
    switch (wi) {
    case 0:
        // R0: upper-right rhombus, sample (x, y) = ((2u - v)/sqrt(3), v)
        spare = (u * 2.0 - v) * SQRT3_INV * s;
        return v * s;
    case 1:
        // R2: lower-right rhombus (reflection of R0 across the x-axis),
        //     sample (x, y) = ((2u - v)/sqrt(3), -v)
        spare = (u * 2.0 - v) * SQRT3_INV * s;
        return -v * s;
    default:
        // R1: left rhombus, sample (x, y) = (-(u + v)/sqrt(3), u - v)
        spare = (-u - v) * SQRT3_INV * s;
        return (u - v) * s;
    }
}