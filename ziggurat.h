// ============================================================================
//  ziggurat.h -- Marsaglia & Tsang (2000) ziggurat, the non-polar CPU baseline.
//
//  256 equal-area horizontal bands over f(x) = exp(-x^2/2).  The tables in
//  ziggurat_table.h are generated and Monte-Carlo verified by
//  make_ziggurat_tables.py; do not hand-edit them.
//
//  Why the tables were derived rather than copied: the published listings were
//  not reproduced from memory (the recalled details were mutually
//  inconsistent), so the equal-area recursion was re-derived and solved by
//  bisection on R.  The derived R = 3.6541528853610092 and
//  V = 0.004928673233974648 agree with the classical published constants to
//  all printed digits, which is an independent check that the construction is
//  the classical one.
//
//  One 32-bit word per sample:
//      idx = w >> 24                      band index, 0..255
//      s   = signed 24-bit value from w   magnitude in [-2^23, 2^23)
//      x   = s * ZIG_WN[idx]              uniform on [-W_idx, W_idx)
//
//  Fast path (98.51% of attempts): |s| <= ZIG_KN[idx], i.e. |x| <= W_{idx+1},
//  the sub-rectangle that is certainly under the curve -- no transcendental
//  and no density test.  Wedge path (1.47%): one extra uniform plus one
//  exp().  Base-band overflow (0.026%): the exact Marsaglia tail sampler,
//  two log() calls per attempt.
//
//  Two caveats worth stating, because the ziggurat is often called "exact":
//    * The output is quantised: x lies on a grid of spacing W_idx / 2^23,
//      at most 4.7e-7 for the base band.  The distribution therefore differs
//      from N(0,1) by O(1e-7), far below the resolution of the tests used
//      here but not zero.
//    * The tail sampler uses uniform_open(), the same clamp the rest of this
//      code base uses for log() arguments.  It truncates |x| at
//      R + ln(1e7)/R = 8.06, removing a probability mass of 7.5e-16.
// ============================================================================
#ifndef ZIGGURAT_H
#define ZIGGURAT_H

#include <cmath>

#include "zg_prng.h"
#include "ziggurat_table.h"

static inline double ziggurat() {
    for (;;) {
        const unsigned w   = zgprng::stream().next_u32();
        const unsigned idx = w >> 24;
        // Low 24 bits -> signed value in [-2^23, 2^23), branch-free.
        const int s = ((int)(w & 0x00FFFFFFu) ^ 0x00800000) - 0x00800000;
        const int a = s < 0 ? -s : s;

        if (a <= ZIG_KN[idx]) return (double)s * ZIG_WN[idx];   // fast path

        if (idx == 0) {
            // Base band, |x| > R: exact tail sampler for the region
            // {|x| > R, 0 <= y <= f(x)}.  Area-preserving by condition (a).
            double u, v;
            do {
                u = -std::log(zgprng::uniform_open()) / ZIG_R;
                v = -std::log(zgprng::uniform_open());
            } while (2.0 * v < u * u);
            const double x = ZIG_R + u;
            return s < 0 ? -x : x;
        }

        // Wedge: the part of the band that sticks out above the curve.
        const double x = (double)s * ZIG_WN[idx];
        const double y = ZIG_YN[idx]
                       + zgprng::uniform() * (ZIG_YN[idx + 1] - ZIG_YN[idx]);
        if (y < std::exp(-0.5 * x * x)) return x;
    }
}

#endif  // ZIGGURAT_H
