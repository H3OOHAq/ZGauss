// ============================================================================
//  zg.cpp  --  Four Gaussian (normal) RNGs + statistical validation + benchmark
//
//  Milestone B4/C4: all generators now draw from the SAME hybrid Tausworthe
//  PRNG as the GPU kernels (see zg_prng.h) instead of the C library rand().
//  The comparison between generators is still apples-to-apples -- one uniform
//  source for all of them -- but it is no longer confounded by rand() being a
//  plain 2^31-period LCG, and CPU and GPU now share one uniform algorithm.
//
//  Implementations:
//    1. marsaglia()       -- classic Marsaglia polar method
//    2. zgauss()          -- Marsaglia/Leva 3-cell triangle rejection
//    3. wallace()         -- Wallace 1996 pool + 2x2 orthogonal rotation
//    4. inverse_cdf()     -- Acklam rational approximation for Phi^{-1}(u)
//    5. ziggurat()        -- Marsaglia-Tsang 256-band ziggurat (ziggurat.h),
//                            the non-polar baseline this paper compares against
//
//  Validation:
//    validate_gaussian() draws a large sample and reports
//      mean, sample stddev, skewness, excess kurtosis,
//      Kolmogorov-Smirnov statistic vs. N(0,1),
//      chi-square goodness-of-fit across bins in [-4, +4].
//
//  Benchmark:
//    benchmark_interleaved() runs K round-robin trials of N calls each -- every
//    trial visits every generator once -- and reports the median, min and max
//    nanoseconds-per-call.  Interleaving matters: the earlier block-ordered
//    scheme (all trials of A, then all trials of B, ...) let clock drift
//    masquerade as a cross-generator speed difference.
//
//  Build (MSVC):   cl /O2 /EHsc /W4 /std:c++17 zg.cpp /Fe:zg.exe
//  Build (MinGW):  g++ -O2 -Wall -Wextra -std=c++17 zg.cpp -o zg.exe
//
//  Run (MSVC):     zg.exe    ~2 minutes at N_BENCH = 10^8, TRIALS = 15
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "zg_prng.h"
#include "ziggurat.h"

// ============================================================================
//                       G E N E R A T O R S
// ============================================================================

// ----------------------------------------------------------------------------
//  1) Marsaglia polar method
// ----------------------------------------------------------------------------
double marsaglia() {
    static double spare;
    static bool   hasSpare = false;

    if (hasSpare) {
        hasSpare = false;
        return spare;
    }

    double u, v, s;
    do {
        u = zgprng::uniform() * 2.0 - 1.0;
        v = zgprng::uniform() * 2.0 - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);

    s = std::sqrt(-2.0 * std::log(s) / s);
    spare    = v * s;
    hasSpare = true;
    return u * s;
}

// ----------------------------------------------------------------------------
//  2) zgauss -- 3-cell triangle rejection
// ----------------------------------------------------------------------------
double zgauss() {
    static double spare;
    static bool   hasSpare = false;

    if (hasSpare) {
        hasSpare = false;
        return spare;
    }

    double u, v, w, s;
    do {
        w = zgprng::uniform() * 3.0;
        v = zgprng::uniform();
        u = w - (int)w;
        s = u * u + v * v - u * v;
    } while (s >= 0.75 || s == 0.0);

    s = std::sqrt(-1.5 * (std::log(s) + 0.28768207245178085) / s);
    hasSpare = true;

    switch ((int)w) {
    case 0:
        spare = (u * 2 - v) * 0.5773502691896258 * s;
        return v * s;
    case 1:
        spare = (u * 2 - v) * 0.5773502691896258 * s;
        return -v * s;
    default:
        spare = (-u - v) * 0.5773502691896258 * s;
        return (u - v) * s;
    }
}

// ----------------------------------------------------------------------------
//  2b) zgauss8 -- 4-cell octagonal (rhombic) variant
// ----------------------------------------------------------------------------
double zgauss8() {
    static double spare;
    static bool   hasSpare = false;

    if (hasSpare) {
        hasSpare = false;
        return spare;
    }

    constexpr double OCT_BOUND = 0.8535533905932737;   // 1/R^2 = (2+sqrt(2))/4
    constexpr double OCT_LOG   = 0.15834718382037496;  // -log((2+sqrt(2))/4)
    constexpr double R_SQRT2_2 = 0.7071067811865476;   // sqrt(2)/2
    constexpr double R_SQRT2   = 1.4142135623730951;   // sqrt(2)
    double u, v, w, s;
    do {
        w = zgprng::uniform() * 4.0;
        v = zgprng::uniform();
        u = w - (int)w;
        if (u + v > 1.0) { u -= 1.0; v -= 1.0; }
        s = u * u + v * v + R_SQRT2 * u * v;
    } while (s >= OCT_BOUND || s == 0.0);

    s = std::sqrt(-2.0 * (std::log(s) + OCT_LOG) / s);
    const int    wi = (int)w;
    const double a  = (u + v * R_SQRT2_2) * s;
    const double b  =  v * R_SQRT2_2 * s;
    hasSpare = true;
    switch (wi) {
        case 0: spare =  a; return  b;
        case 1: spare =  a; return -b;
        case 2: spare =  b; return  a;
        default: spare = -b; return  a;
    }
}

// ----------------------------------------------------------------------------
//  2c) Box--Muller (1958) -- trigonometric 2-uniform-to-2-normal transform.
//  X = sqrt(-2 ln U) cos(2 pi V),  Y = sqrt(-2 ln U) sin(2 pi V).
//  Two rand() calls plus sin+cos per output.  Spare-cached.
// ----------------------------------------------------------------------------
double box_muller() {
    static double spare; static bool hasSpare = false;
    if (hasSpare) { hasSpare = false; return spare; }
    double u, v;
    // Strictly inside (0, 1) so log(u) is finite
    u = zgprng::uniform_open();
    v = zgprng::uniform();
    const double r = std::sqrt(-2.0 * std::log(u));
    const double th = 2.0 * 3.14159265358979323846 * v;
    spare = r * std::sin(th);
    hasSpare = true;
    return r * std::cos(th);
}

// ----------------------------------------------------------------------------
//  3) Wallace (1996) pool + Walsh-Hadamard orthogonal transform.
//
//  Wallace's idea: keep a pool of pre-computed N(0, 1) numbers; when the pool
//  is empty, apply an orthogonal transform to every pool entry.  Because the
//  transform is orthogonal, the joint distribution stays N(0, I) and every
//  pool entry remains marginally standard normal.
//
//  This implementation follows the recipe from Howes & Thomas, GPU Gems 3
//  ch. 37 (NVIDIA 2007), which improves on the 2x2-rotation Wallace variant:
//    * Uses a 4x4 Walsh-Hadamard block transform -- cheaper than 2x2 rotation
//      (only additions/subtractions + one /2; no multiplications) and, being
//      a full-rank block, mixes all four block entries together.
//    * Performs WAL_PASSES passes per refill, with a cheap LCG permutation
//      in between, so the output values depend on many pool entries instead
//      of just two -- essential for kurtosis to stay at 0.
//    * Multiplies each refill output by a small chi2 correction factor to
//      counteract the slight kurtosis drift that pure transforms incur.
//
//  Initialisation needs WAL_POOL calls to marsaglia(); thereafter no rand()
//  and no transcendentals are required, and the per-call cost amortises to
//  essentially an array fetch + pointer bump.
//
//  References:
//    C. S. Wallace, "Fast Pseudorandom Generators for Normal and Exponential
//      Variates", ACM TOMS 22(1), 1996.
//    L. Howes & D. Thomas, "Efficient Random Number Generation and Application
//      Using CUDA", GPU Gems 3 ch. 37, NVIDIA 2007.
// ----------------------------------------------------------------------------

// Pool geometry: WAL_POOL entries, processed in WAL_BLOCK-element groups.
// WAL_POOL must be a multiple of WAL_BLOCK; WAL_BLOCK must be a power of 2.
static const int WAL_POOL  = 262144;          // 2^18 = 262144 normals
static const int WAL_BLOCK = 4;                // 4x4 Walsh-Hadamard blocks
static const int WAL_PASSES = 2;               // passes per refill (>= 1)

static double wal_pool[WAL_POOL];
static int    wal_pos    = WAL_POOL;          // force refill on first call
static bool   wal_inited = false;

// chi-square correction, COMPUTED rather than tuned.
//
// The pool transform is orthogonal, so sum(pool^2) is preserved EXACTLY for
// the whole life of the pool: whatever the 1024-sample initialisation drew
// (relative sd ~ sqrt(2/1024) = 4.4%) stays forever.  A global constant tuned
// against one particular draw therefore only looks right by coincidence --
// with the new PRNG the same constant 1.0043 left the output variance at
// 0.999177 while the raw pool sat at 0.990636, i.e. it was correcting a
// deficit that happened to be there.  On the GPU this was measured directly:
// over 8 pool seeds the global constant gave chi-square mean 70.0 (df = 21,
// 95% critical 32.7) against 21.98 for the computed correction.
//
// GPU Gems 3 Listing 37-7 takes a per-(block, loop) chi2 correction ARRAY for
// exactly this reason; since the transform is exactly norm preserving, one
// value per pool is enough.  The scale is applied to the OUTPUT, never to the
// pool, so it cannot compound across refills.
static double wal_scale = 1.0;

// Permutation LCG (Howes & Thomas use mod-M LCG; quality is irrelevant
// here -- only the permutation property matters).
static unsigned wal_perm_state = 0xC0FFEEu;
static unsigned wal_perm_salt  = 0u;
static const unsigned WAL_LCG_A = 241u;
static const unsigned WAL_LCG_C = 59u;

// ---------- core primitives -------------------------------------------------

// Walsh-Hadamard transform on a 4-element block (in place).
// From Howes & Thomas, Listing 37-6:
//     t = (b[0]+b[1]+b[2]+b[3])/2
//     b[0] = b[0] - t
//     b[1] = b[1] - t
//     b[2] = t - b[2]
//     b[3] = t - b[3]
// Preserves sum-of-squares (orthogonal) and is reversible up to sign.
// Cost: 7 add/sub + 1 div-by-2.
static inline void wal_hadamard4(double* b) {
    const double t = (b[0] + b[1] + b[2] + b[3]) * 0.5;
    b[0] -= t;
    b[1] -= t;
    b[2] =  t - b[2];
    b[3] =  t - b[3];
}

// One full transform pass over the pool: apply WAL_BLOCK-point Hadamard
// blocks.  The block stride is chosen so adjacent blocks don't overlap.
static void wal_transform_pass() {
    // Process in groups of WAL_BLOCK * STRIDE so blocks don't share data.
    // For WAL_BLOCK=4, stride = WAL_POOL / WAL_BLOCK / WAL_BLOCK passes? No:
    // simpler -- iterate the pool in WAL_BLOCK-sized blocks.
    for (int i = 0; i < WAL_POOL; i += WAL_BLOCK) {
        wal_hadamard4(&wal_pool[i]);
    }
}

// Cheap LCG step + return value in [0, WAL_POOL).
static inline int wal_next_perm_index() {
    wal_perm_state = (wal_perm_state * WAL_LCG_A + WAL_LCG_C);
    return (int)((wal_perm_state ^ wal_perm_salt) & (unsigned)(WAL_POOL - 1));
}

// Random permutation: swap pool entries into a new order using a sequence of
// distinct pseudo-random indices.  This is the mixing step recommended by
// Howes & Thomas.  Cheap O(WAL_POOL) and only needs to invalidate cache.
//
// The LCG's low bits have period WAL_POOL, so without the per-call salt every
// permute() would replay the same index sequence and the pool would evolve
// under one fixed map (measured: the pool mean alternated exactly +-0.000678
// from refill to refill).  Swapping stays a permutation for any index
// sequence, so the salt is safe.
static void wal_random_permute() {
    ++wal_perm_salt;
    wal_perm_salt *= 0x9E3779B9u;   // avalanche, so the low bits differ per call
    for (int i = 0; i < WAL_POOL; ++i) {
        const int j = wal_next_perm_index();
        const double tmp = wal_pool[i];
        wal_pool[i] = wal_pool[j];
        wal_pool[j] = tmp;
    }
}

static void wal_refill() {
    for (int p = 0; p < WAL_PASSES; ++p) {
        wal_transform_pass();
        wal_random_permute();
    }
    // NOTE: the chi2 factor is deliberately NOT written into the pool here.
    // The pool is refilled many times over a long run, so scaling it in place
    // makes the correction compound as WAL_CHI2^k (measured: sd drifts
    // 1.0000 -> 1.0301 over 8 refills).  It is applied as a scale on the
    // output instead, which is what GPU Gems 3 Listing 37-7 does.
    wal_pos = 0;
}

static void wal_init() {
    for (int i = 0; i < WAL_POOL; ++i) wal_pool[i] = marsaglia();
    double ss = 0.0;
    for (int i = 0; i < WAL_POOL; ++i) ss += wal_pool[i] * wal_pool[i];
    wal_scale = std::sqrt((double)WAL_POOL / ss);
    wal_pos = 0;
    wal_perm_state = 0xC0FFEEu ^ (unsigned)WAL_POOL;  // seed per pool size
}

double wallace() {
    if (!wal_inited) { wal_init(); wal_inited = true; }
    if (wal_pos >= WAL_POOL) wal_refill();
    // chi2 scale on the output, so the correction cannot compound.
    return wal_scale * wal_pool[wal_pos++];
}

// ----------------------------------------------------------------------------
//  4) Inverse transform sampling: u ~ U(0, 1), x = Phi^{-1}(u).
//
//  Acklam's rational approximation; max error ~ 1e-9 over (0, 1).  Three
//  branches cover the left tail, the central region, and the right tail.
// ----------------------------------------------------------------------------
static double inv_norm_cdf(double p) {
    // p strictly in (0, 1)
    static const double a[6] = {
        -3.969683028665376e+01,  2.209460984245205e+02,
        -2.759285104469687e+02,  1.383577518672690e+02,
        -3.066479806614716e+01,  2.506628277459239e+00
    };
    static const double b[5] = {
        -5.447609879822406e+01,  1.615858368580409e+02,
        -1.556989798598866e+02,  6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00,  2.938163982698783e+00
    };
    static const double d[5] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00,
         1.0
    };

    if (p < 0.02425) {
        const double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
               (((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + d[4]));
    }
    if (p > 0.97575) {
        const double q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
                (((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + d[4]));
    }
    const double q = p - 0.5;
    const double r = q * q;
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
}

double inverse_cdf() {
    // Strictly inside (0, 1) so we never feed 0/1 to log().
    const double u = zgprng::uniform_open();
    return inv_norm_cdf(u);
}

// ============================================================================
//                       V A L I D A T I O N   S U I T E
// ============================================================================

struct GaussStats {
    long   count;
    double mean;
    double stddev;          // sample stddev (n-1 denominator)
    double skewness;        // = m3 / n
    double excess_kurt;     // = m4 / n - 3
    double minv;
    double maxv;
};

static GaussStats compute_stats(const std::vector<double>& xs) {
    GaussStats s{};
    s.count = (long)xs.size();
    if (s.count < 2) return s;

    double sum = 0.0;
    s.minv = s.maxv = xs[0];
    for (double v : xs) {
        sum += v;
        if (v < s.minv) s.minv = v;
        if (v > s.maxv) s.maxv = v;
    }
    s.mean = sum / s.count;

    double ss = 0.0;
    for (double v : xs) {
        const double d = v - s.mean;
        ss += d * d;
    }
    s.stddev = std::sqrt(ss / (s.count - 1));

    double m3 = 0.0, m4 = 0.0;
    for (double v : xs) {
        const double d  = (v - s.mean) / s.stddev;
        const double d2 = d * d;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    s.skewness    = m3 / s.count;
    s.excess_kurt = m4 / s.count - 3.0;
    return s;
}

static double normal_cdf(double x) {
    return 0.5 * std::erfc(-x * 0.70710678118654752440);   // 1/sqrt(2)
}

static double ks_statistic(std::vector<double> xs) {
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

static double chi2_statistic(const std::vector<double>& xs,
                             int bins, double range) {
    std::vector<long> counts(bins, 0);
    long low_tail = 0, high_tail = 0;
    const double binW = 2.0 * range / bins;
    const long   n    = (long)xs.size();

    for (double v : xs) {
        if      (v < -range) { low_tail++;  }
        else if (v >=  range) { high_tail++; }
        else {
            int b = (int)((v + range) / binW);
            if (b < 0)        b = 0;
            if (b >= bins)    b = bins - 1;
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

static void validate_gaussian(const char* name,
                              const std::function<double()>& gen,
                              long N) {
    std::vector<double> samples;
    samples.reserve(N);
    for (long i = 0; i < N; ++i) samples.push_back(gen());

    GaussStats s   = compute_stats(samples);
    double     ks  = ks_statistic(samples);
    double     chi = chi2_statistic(samples, /*bins=*/20, /*range=*/4.0);

    const double tol_mean   = 0.020;
    const double tol_stddev = 0.020;
    const double tol_skew   = 0.050;
    const double tol_kurt   = 0.100;

    const bool ok_mean   = std::fabs(s.mean)         < tol_mean;
    const bool ok_stddev = std::fabs(s.stddev - 1.0) < tol_stddev;
    const bool ok_skew   = std::fabs(s.skewness)     < tol_skew;
    const bool ok_kurt   = std::fabs(s.excess_kurt)  < tol_kurt;
    const bool pass      = ok_mean && ok_stddev && ok_skew && ok_kurt;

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
    std::printf("  min / max                    :  %.3f / %.3f\n",
                s.minv, s.maxv);
    std::printf("  Kolmogorov-Smirnov statistic :  %.5f         (~ 1.36/sqrt(N) ~= 0.00304)\n",
                ks);
    // 20 bins + 2 tail bins = 22 categories, total fixed at N -> df = 21.
    std::printf("  chi-square (20 bins + tails) :  %.2f          (df = 21, 95%% critical = 32.7)\n",
                chi);
    std::printf("  ----> %s\n", pass ? "PASS: looks like N(0, 1)"
                                    : "FAIL: outside tolerances");
}

// ============================================================================
//                       P E R F O R M A N C E   B E N C H
// ============================================================================

struct Algo {
    const char*             name;
    std::function<double()> gen;
};

struct BenchResult {
    std::string name;
    double      avg_ns;      // median of trials
    double      min_ns;      // fastest trial
    double      max_ns;      // slowest trial
    double      total_ms;    // wall time of the median trial
};

// Round-robin interleaved benchmark: each trial runs every generator once, so
// any clock or thermal drift across the sweep is shared equally by all of them.
// The previous block-ordered scheme (all trials of generator A, then all trials
// of generator B, ...) was found on the GPU side to manufacture spurious
// cross-generator gaps of up to 2.6x between arithmetically identical kernels.
static std::vector<BenchResult> benchmark_interleaved(const std::vector<Algo>& algos,
                                                      long iters, int trials) {
    const size_t n = algos.size();
    volatile double sink = 0.0;

    for (const auto& a : algos)
        for (int i = 0; i < 50000; ++i) sink += a.gen();      // warm up each

    std::vector<std::vector<double>> trial_ns(n);
    for (auto& v : trial_ns) v.reserve(trials);

    for (int t = 0; t < trials; ++t) {
        for (size_t k = 0; k < n; ++k) {
            auto t0 = std::chrono::high_resolution_clock::now();
            for (long i = 0; i < iters; ++i) sink += algos[k].gen();
            auto t1 = std::chrono::high_resolution_clock::now();
            const double ns = static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            trial_ns[k].push_back(ns);
        }
    }
    (void)sink;

    std::vector<BenchResult> out;
    out.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        std::sort(trial_ns[k].begin(), trial_ns[k].end());
        const double med = trial_ns[k][trials / 2];
        out.push_back({ algos[k].name,
                        med / iters,
                        trial_ns[k].front() / iters,
                        trial_ns[k].back()  / iters,
                        med / 1.0e6 });
    }
    return out;
}

static void print_bench_table(const std::vector<BenchResult>& rs) {
    double best = rs[0].avg_ns;
    for (auto& r : rs) if (r.avg_ns < best) best = r.avg_ns;

    std::printf("\n  %-44s  %10s  %10s  %10s  %8s  %10s\n",
                "Algorithm", "ns/call", "min", "max", "rel.", "trial ms");
    std::printf("  %-44s  %10s  %10s  %10s  %8s  %10s\n",
                "--------------------------------------------",
                "----------", "----------", "----------", "--------", "----------");
    for (auto& r : rs) {
        std::printf("  %-44s  %10.2f  %10.2f  %10.2f  %7.2fx  %10.2f\n",
                    r.name.c_str(), r.avg_ns, r.min_ns, r.max_ns,
                    r.avg_ns / best, r.total_ms);
    }
}

// ============================================================================
//                                  D R I V E R
// ============================================================================
int main() {
    zgprng::seed_stream(20260704u);    // fixed seed for reproducibility

    const std::vector<Algo> algos = {
        { "marsaglia()    -- Marsaglia polar method",          marsaglia   },
        { "box_muller()   -- Box--Muller (sin/cos pair)",     box_muller  },
        { "zgauss()       -- 3-cell triangle rejection",       zgauss      },
        { "zgauss8()      -- 4-cell octagonal variant",        zgauss8     },
        { "wallace()      -- Wallace pool + Walsh-Hadamard", wallace     },
        { "ziggurat()     -- Marsaglia-Tsang 256-band",        ziggurat    },
    };

    const long N_VALID = 200000;
    const long N_BENCH = 100000000L;     // 10^8 calls per trial
    const int  TRIALS  = 15;             // interleaved, matching the GPU sweep

    std::printf("\n############  GAUSSIAN RANDOMNESS VALIDATION  (N = %ld)  ############\n",
                N_VALID);
    for (const auto& a : algos) validate_gaussian(a.name, a.gen, N_VALID);

    std::printf("\n\n############  PERFORMANCE BENCHMARK  (%ld calls x %d interleaved trials, median)  ############\n",
                N_BENCH, TRIALS);
    print_bench_table(benchmark_interleaved(algos, N_BENCH, TRIALS));

    return 0;
}