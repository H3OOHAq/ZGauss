// ============================================================================
//  md_lj.cpp -- End-to-end Lennard-Jones MD with Langevin thermostat, used as
//              an application benchmark for the ZGauss paper.  Compares the
//              five Gaussian random number generators (Marsaglia polar,
//              Box-Muller, ZGauss hexagonal polar, Wallace fastnorm and the
//              Marsaglia-Tsang ziggurat) in a realistic setting where Gaussian
//              samples are consumed in bulk by the thermostat.
//
//  System:    N = MD_N  Lennard-Jones particles in a cubic box with periodic
//             boundary conditions.  Initial configuration = simple cubic
//             lattice; velocities drawn from a Maxwell-Boltzmann distribution
//             at T_init = 1.0 (in LJ units).
//
//  Integrator:  velocity-Verlet splitting of the Langevin equation,
//                 v_{n+1/2} = v_n + (F_n/m - gamma v_n) dt/2 + sigma sqrt(dt/2) eta_n
//                 x_{n+1}   = x_n + v_{n+1/2} dt
//                 F_{n+1}   = -grad U(x_{n+1})
//                 v_{n+1}   = v_{n+1/2} + (F_{n+1}/m - gamma v_{n+1/2}) dt/2 + sigma sqrt(dt/2) eta_{n+1}
//             where eta_n are i.i.d. N(0,1) in 3N dimensions and the
//             fluctuation-dissipation theorem fixes sigma = sqrt(2 gamma kT).
//
//  RNG usage: 6N Gaussian samples per timestep (3N per half-kick).  At N=216,
//             50000 production steps = 6.48e7 samples per generator.
//
//  Output:    md_bench.txt -- per-generator mean energy, mean T, g(r) peak,
//                            wall-clock time, samples/sec.
//
//  NOTE: this code uses fixed-size raw double arrays in place of std::vector
//        because the vector-based version produced undefined behaviour on
//        MSVC + Windows during the MD class construction.  The arrays are
//        generously sized (MD_MAX = 1024) so the same code runs at any N up
//        to that limit.
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "zg_prng.h"
#include "ziggurat.h"

static FILE* DBG_LOG = nullptr;
static struct InitDbgLog {
    InitDbgLog() {
        std::setbuf(stdout, nullptr);
        DBG_LOG = std::fopen("md_debug.log", "w");
    }
} _init_dbg_log;

// ----------------------------------------------------------------------------
//   Random number generators -- identical maths to zg.cpp / zg_gpu.cu
// ----------------------------------------------------------------------------

// Box--Muller (1958): trigonometric 2-uniform-to-2-normal transform,
//   X = sqrt(-2 ln U) cos(2 pi V),  Y = sqrt(-2 ln U) sin(2 pi V)
// Spare-cached, so one sin + one cos per two outputs.  Same maths as
// zg.cpp's box_muller().
static double box_muller() {
    static double spare; static bool has_spare = false;
    if (has_spare) { has_spare = false; return spare; }
    // Strictly inside (0, 1) so log(u) is finite
    const double u = zgprng::uniform_open();
    const double v = zgprng::uniform();
    const double r  = std::sqrt(-2.0 * std::log(u));
    const double th = 2.0 * 3.14159265358979323846 * v;
    spare     = r * std::sin(th);
    has_spare = true;
    return r * std::cos(th);
}

// Marsaglia (polar / rejection) method.
static double marsaglia() {
    static double spare; static bool hasSpare = false;
    if (hasSpare) { hasSpare = false; return spare; }
    double u, v, s;
    do {
        u = zgprng::uniform() * 2.0 - 1.0;
        v = zgprng::uniform() * 2.0 - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    s = std::sqrt(-2.0 * std::log(s) / s);
    spare = v * s; hasSpare = true;
    return u * s;
}

static double zgauss() {
    static double spare; static bool hasSpare = false;
    if (hasSpare) { hasSpare = false; return spare; }
    constexpr double SQRT3_INV = 0.57735026918962576450;
    constexpr double LN43      = 0.28768207245178092741;
    double u, v, w, s;
    do {
        w = zgprng::uniform() * 3.0;
        v = zgprng::uniform();
        u = w - (int)w;
        s = u * u + v * v - u * v;
    } while (s >= 0.75 || s == 0.0);
    s = std::sqrt(-1.5 * (std::log(s) + LN43) / s);
    const int wi = (int)w;
    // Without this the spare written below is never consumed: every call would
    // redo the whole rejection + log + sqrt and throw the partner away, which
    // measured as a 1.9x per-call cost against zg.cpp's correct copy.
    hasSpare = true;
    switch (wi) {
        case 0: spare = (u * 2.0 - v) * SQRT3_INV * s; return  v * s;
        case 1: spare = (u * 2.0 - v) * SQRT3_INV * s; return -v * s;
        default: spare = (-u - v) * SQRT3_INV * s; return (u - v) * s;
    }
}

static double zgauss8() {
    static double spare; static bool hasSpare = false;
    if (hasSpare) { hasSpare = false; return spare; }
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
    const int wi = (int)w;
    const double a = (u + v * R_SQRT2_2) * s;
    const double b =  v * R_SQRT2_2 * s;
    // 4-way switch: matches the reference CPU code in test_zgauss8.cpp
    // exactly.  Each pair of successive calls returns one of (a, b) in
    // each call, with sign pattern determined by wi = (int)w.
    // Same missing-spare bug as zgauss() above; see the note there.
    hasSpare = true;
    switch (wi) {
        case 0: spare =  a; return  b;
        case 1: spare =  a; return -b;
        case 2: spare =  b; return  a;
        default: spare = -b; return  a;
    }
}

// ----------------------------------------------------------------------------
//  Wallace (1996) pool + Walsh-Hadamard orthogonal transform, following
//  Howes & Thomas, GPU Gems 3 ch. 37 (NVIDIA 2007).
//
//  Wallace needs no uniform PRNG at run time: it keeps a pool of numbers that
//  are already Gaussian and applies an ORTHOGONAL transform to it, which
//  maps N(0, I) to N(0, I) exactly, so every new pool is again a pool of
//  standard normals.  Two details matter for quality:
//    * the pool must be read through a pseudorandom PERMUTATION -- the
//      chapter reports that nonrandom permutations fail statistical tests;
//    * the pool is transformed several times per refill (WAL_PASSES).
//  The pool itself is seeded once by a separate Gaussian generator; that
//  seeding step is not part of the Wallace transform.
//
//  The chi2 correction is applied as a scale on the OUTPUT, never by
//  mutating the pool: the pool is refilled many times, so writing the factor
//  into the pool makes the correction compound as WAL_CHI2^k.
// ----------------------------------------------------------------------------

static constexpr int    WAL_POOL   = 1024;   // pool size (multiple of WAL_BLOCK)
static constexpr int    WAL_BLOCK  = 4;      // 4x4 Walsh-Hadamard blocks
static constexpr int    WAL_PASSES = 2;      // transform passes per refill

static double   wal_pool[WAL_POOL];
static int      wal_pos    = WAL_POOL;       // force a transform before the 1st call
static bool     wal_inited = false;
static unsigned wal_perm_state = 0xC0FFEEu;
static unsigned wal_perm_salt  = 0u;

// chi-square correction, COMPUTED rather than tuned.
//
// The pool transform is orthogonal, so sum(pool^2) is preserved EXACTLY for
// the whole life of the pool.  A global constant 1.0043 therefore only looks
// right for one particular initial draw: with the hybrid Tausworthe PRNG the
// raw pool sat at sum2/K = 0.990636 and the constant brought the output to
// 0.999177 by coincidence, not by construction.  Measured on the GPU over 8
// pool seeds, the global constant gave chi-square mean 70.0 against 21.98 for
// the computed correction (df = 21, 95% critical 32.7).
static double wal_scale = 1.0;
// Permutation LCG -- same constants as GPU Gems 3 Listing 37-7.  Only the
// permutation property matters here, not the statistical quality.
static constexpr unsigned WAL_LCG_A = 241u;
static constexpr unsigned WAL_LCG_C = 59u;

// Walsh-Hadamard transform on a 4-element block, in place (GPU Gems 3,
// Listing 37-6).  Orthogonal: preserves the sum of squares.
static inline void wal_hadamard4(double* b) {
    const double t = (b[0] + b[1] + b[2] + b[3]) * 0.5;
    b[0] -= t;
    b[1] -= t;
    b[2] =  t - b[2];
    b[3] =  t - b[3];
}

static inline int wal_next_perm_index() {
    wal_perm_state = wal_perm_state * WAL_LCG_A + WAL_LCG_C;
    return (int)((wal_perm_state ^ wal_perm_salt) & (unsigned)(WAL_POOL - 1));
}

// A sequence of transpositions is always a permutation: every pool value is
// visited exactly once.
static void wal_random_permute() {
    // The LCG's low bits have period WAL_POOL, so without a per-call salt
    // every permute() would replay the same index sequence and the pool would
    // evolve under one fixed map (measured: the pool mean alternated exactly
    // +-0.0285 from refill to refill).  Swapping stays a permutation for any
    // index sequence, so the salt is safe.
    ++wal_perm_salt;
    wal_perm_salt *= 0x9E3779B9u;   // avalanche, so the low bits differ per call
    for (int i = 0; i < WAL_POOL; ++i) {
        const int    j   = wal_next_perm_index();
        const double tmp = wal_pool[i];
        wal_pool[i] = wal_pool[j];
        wal_pool[j] = tmp;
    }
}

static void wal_refill() {
    for (int p = 0; p < WAL_PASSES; ++p) {
        for (int i = 0; i < WAL_POOL; i += WAL_BLOCK) wal_hadamard4(&wal_pool[i]);
        wal_random_permute();
    }
    wal_pos = 0;
}

static void wal_init() {
    // Seeding only: a separate Gaussian generator fills the pool once.
    for (int i = 0; i < WAL_POOL; ++i) wal_pool[i] = box_muller();
    double ss = 0.0;
    for (int i = 0; i < WAL_POOL; ++i) ss += wal_pool[i] * wal_pool[i];
    wal_scale = std::sqrt((double)WAL_POOL / ss);
    wal_perm_state = 0xC0FFEEu ^ (unsigned)WAL_POOL;
}

static double wallace() {
    if (!wal_inited) { wal_init(); wal_inited = true; }
    if (wal_pos >= WAL_POOL) wal_refill();
    // chi2 scale applied to the output, so it cannot compound across refills.
    return wal_scale * wal_pool[wal_pos++];
}

// ----------------------------------------------------------------------------
//   MD core (using raw arrays to avoid vector-related UB on MSVC)
// ----------------------------------------------------------------------------

static constexpr int    MD_MAX     = 1024;
static constexpr int    MD_N       = 216;
static constexpr double MD_L       = 6.32;
static constexpr double MD_RC      = 2.5;
static constexpr double MD_T       = 1.0;
static constexpr double MD_GAMMA   = 1.0;
static constexpr double MD_DT      = 0.005;

struct MD {
    int    N;
    double L;
    double rc2;
    double T;
    double gamma;
    double sigma;
    double dt;
    double x[MD_MAX], y[MD_MAX], z[MD_MAX];
    double vx[MD_MAX], vy[MD_MAX], vz[MD_MAX];
    double fx[MD_MAX], fy[MD_MAX], fz[MD_MAX];
    double g_r[200];
    int    g_count[200];
    int    g_bins;
    double g_dr;
    double g_max;
    std::function<double()> gauss_unit;

    MD(int N_, double L_, double rc, double T_, double gamma_, double dt_)
        : N(N_), L(L_), rc2(rc*rc), T(T_), gamma(gamma_), sigma(std::sqrt(2*gamma_*T_)), dt(dt_) {
        g_bins  = 200;
        g_dr    = (rc - 0.5) / g_bins;
        g_max   = rc;
        std::memset(g_count, 0, sizeof(g_count));
    }

    void initialise() {
        std::printf("        init: factorise...\n"); std::fflush(stdout);
        int nx = 1, ny = 1, nz = N;
        for (int a = 1; a * a * a <= N; ++a) {
            for (int b = a; a * b * b <= N; ++b) {
                if (N % (a * b) != 0) continue;
                int c = N / (a * b);
                if (c < b) continue;
                int old_spread = nz - nx, new_spread = c - a;
                if (new_spread < old_spread) { nx = a; ny = b; nz = c; }
            }
        }
        std::printf("        init: lattice %d x %d x %d\n", nx, ny, nz); std::fflush(stdout);
        double ax = L / nx, ay = L / ny, az = L / nz;
        int idx = 0;
        for (int ix = 0; ix < nx; ++ix)
        for (int iy = 0; iy < ny; ++iy)
        for (int iz = 0; iz < nz; ++iz) {
            x[idx] = (ix + 0.5) * ax;
            y[idx] = (iy + 0.5) * ay;
            z[idx] = (iz + 0.5) * az;
            ++idx;
        }
        std::printf("        init: velocities...\n"); std::fflush(stdout);
        for (int i = 0; i < N; ++i) {
            vx[i] = std::sqrt(T) * gauss_unit();
            vy[i] = std::sqrt(T) * gauss_unit();
            vz[i] = std::sqrt(T) * gauss_unit();
        }
        std::printf("        init: remove COM...\n"); std::fflush(stdout);
        double sx = 0, sy = 0, sz = 0;
        for (int i = 0; i < N; ++i) { sx += vx[i]; sy += vy[i]; sz += vz[i]; }
        sx /= N; sy /= N; sz /= N;
        for (int i = 0; i < N; ++i) { vx[i] -= sx; vy[i] -= sy; vz[i] -= sz; }
        std::printf("        init: compute_forces...\n"); std::fflush(stdout);
        compute_forces();
        std::printf("        init: done\n"); std::fflush(stdout);
    }

    void compute_forces() {
        std::memset(fx, 0, sizeof(fx));
        std::memset(fy, 0, sizeof(fy));
        std::memset(fz, 0, sizeof(fz));
        const double rc2 = this->rc2;
        const double L   = this->L;
        for (int i = 0; i < N - 1; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double dx = x[i] - x[j];
                double dy = y[i] - y[j];
                double dz = z[i] - z[j];
                if (dx >  L/2) dx -= L; else if (dx < -L/2) dx += L;
                if (dy >  L/2) dy -= L; else if (dy < -L/2) dy += L;
                if (dz >  L/2) dz -= L; else if (dz < -L/2) dz += L;
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 >= rc2 || r2 < 1e-12) continue;
                double r2i = 1.0 / r2;
                double r6i = r2i * r2i * r2i;
                double fmag = 24.0 * r2i * r6i * (2.0 * r6i - 1.0);
                fx[i] += fmag * dx;  fy[i] += fmag * dy;  fz[i] += fmag * dz;
                fx[j] -= fmag * dx;  fy[j] -= fmag * dy;  fz[j] -= fmag * dz;
            }
        }
    }

    void step() {
        const double half_dt = 0.5 * dt;
        const double kT_factor = sigma * std::sqrt(dt / 2.0);  // per half-kick
        for (int i = 0; i < N; ++i) {
            double ex = gauss_unit();
            double ey = gauss_unit();
            double ez = gauss_unit();
            vx[i] += (fx[i] - gamma * vx[i]) * half_dt + kT_factor * ex;
            vy[i] += (fy[i] - gamma * vy[i]) * half_dt + kT_factor * ey;
            vz[i] += (fz[i] - gamma * vz[i]) * half_dt + kT_factor * ez;
        }
        for (int i = 0; i < N; ++i) {
            x[i] += vx[i] * dt;
            y[i] += vy[i] * dt;
            z[i] += vz[i] * dt;
            if      (x[i] <   0) x[i] += L;
            else if (x[i] >=  L) x[i] -= L;
            if      (y[i] <   0) y[i] += L;
            else if (y[i] >=  L) y[i] -= L;
            if      (z[i] <   0) z[i] += L;
            else if (z[i] >=  L) z[i] -= L;
        }
        compute_forces();
        for (int i = 0; i < N; ++i) {
            double ex = gauss_unit();
            double ey = gauss_unit();
            double ez = gauss_unit();
            vx[i] += (fx[i] - gamma * vx[i]) * half_dt + kT_factor * ex;
            vy[i] += (fy[i] - gamma * vy[i]) * half_dt + kT_factor * ey;
            vz[i] += (fz[i] - gamma * vz[i]) * half_dt + kT_factor * ez;
        }
    }

    // Variant used only for the per-component timing path in run_one(): same
    // integrator arithmetic as step() but without the six gauss_unit() calls.
    void step_no_rng() {
        const double half_dt = 0.5 * dt;
        const double kT_factor = sigma * std::sqrt(dt / 2.0);
        for (int i = 0; i < N; ++i) {
            vx[i] += (fx[i] - gamma * vx[i]) * half_dt;
            vy[i] += (fy[i] - gamma * vy[i]) * half_dt;
            vz[i] += (fz[i] - gamma * vz[i]) * half_dt;
        }
        for (int i = 0; i < N; ++i) {
            x[i] += vx[i] * dt;
            y[i] += vy[i] * dt;
            z[i] += vz[i] * dt;
            if      (x[i] <   0) x[i] += L;
            else if (x[i] >=  L) x[i] -= L;
            if      (y[i] <   0) y[i] += L;
            else if (y[i] >=  L) y[i] -= L;
            if      (z[i] <   0) z[i] += L;
            else if (z[i] >=  L) z[i] -= L;
        }
        compute_forces();
        for (int i = 0; i < N; ++i) {
            vx[i] += (fx[i] - gamma * vx[i]) * half_dt;
            vy[i] += (fy[i] - gamma * vy[i]) * half_dt;
            vz[i] += (fz[i] - gamma * vz[i]) * half_dt;
        }
    }

    void update_rdf() {
        for (int i = 0; i < N - 1; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double dx = x[i] - x[j];
                double dy = y[i] - y[j];
                double dz = z[i] - z[j];
                if (dx >  L/2) dx -= L; else if (dx < -L/2) dx += L;
                if (dy >  L/2) dy -= L; else if (dy < -L/2) dy += L;
                if (dz >  L/2) dz -= L; else if (dz < -L/2) dz += L;
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 >= g_max*g_max) continue;
                int b = (int)(std::sqrt(r2) / g_dr);
                if (b >= 0 && b < g_bins) g_count[b]++;
            }
        }
    }

    void normalise_rdf(long M) {
        const double rho = N / (L*L*L);
        const double pi  = 3.14159265358979323846;
        for (int b = 0; b < g_bins; ++b) {
            double r   = (b + 0.5) * g_dr;
            double shell_volume = 4.0 * pi * r * r * g_dr;
            double n_ideal = rho * (double)N * shell_volume * 0.5;
            g_r[b] = (g_count[b] / (double)M) / n_ideal;
        }
    }

    double kinetic_energy() const {
        double ke = 0;
        for (int i = 0; i < N; ++i)
            ke += 0.5 * (vx[i]*vx[i] + vy[i]*vy[i] + vz[i]*vz[i]);
        return ke;
    }

    double instantaneous_T() const {
        return 2.0 * kinetic_energy() / (3.0 * N);
    }

    double potential_energy() const {
        double pe = 0;
        const double rc2 = this->rc2;
        const double L = this->L;
        for (int i = 0; i < N - 1; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double dx = x[i] - x[j];
                double dy = y[i] - y[j];
                double dz = z[i] - z[j];
                if (dx >  L/2) dx -= L; else if (dx < -L/2) dx += L;
                if (dy >  L/2) dy -= L; else if (dy < -L/2) dy += L;
                if (dz >  L/2) dz -= L; else if (dz < -L/2) dz += L;
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 >= rc2 || r2 < 1e-12) continue;
                double r2i = 1.0 / r2;
                double r6i = r2i * r2i * r2i;
                pe += 4.0 * r6i * (r6i - 1.0);
            }
        }
        return pe;
    }
};

struct Result {
    std::string name;
    double      wall_time_ms;
    double      rng_time_ms;     // time spent inside the RNG calls only
    double      md_time_ms;      // time spent in MD step (force + integration)
    double      mean_KE, mean_PE, mean_T;
    double      first_rdf_peak;
    double      first_rdf_val;
    long        samples;
};

static Result run_one(const std::string& name, std::function<double()> gauss,
                      const int N, const long n_steps) {
    MD md(MD_N, MD_L, MD_RC, MD_T, MD_GAMMA, MD_DT);
    md.gauss_unit = gauss;
    md.initialise();

    const long warmup = 5000;
    for (long s = 0; s < warmup; ++s) md.step();

    // ---- Timing instrumentation ---------------------------------------------
    // We split wall time into RNG cost vs MD cost by timing each phase
    // separately inside the production loop.  For CPU this is the only way
    // to attribute time to a particular generator, since std::function
    // dispatch hides the call boundary.
    double rng_time_ms = 0, md_time_ms = 0;
    auto t_rng_start = std::chrono::steady_clock::now();
    // First: time ONLY the RNG calls (no MD work) over the whole run.
    // md.step() draws 3N samples in each of its two half-kicks, so a step
    // consumes 6N Gaussian samples; the RNG-only loop must mirror that
    // exactly or rng_ms is not comparable with md_ms.
    const long rng_calls_per_step = 6L * (long)N;
    for (long s = 0; s < n_steps; ++s) {
        for (long c = 0; c < rng_calls_per_step; ++c) (void)gauss();
    }
    auto t_rng_end = std::chrono::steady_clock::now();
    rng_time_ms = std::chrono::duration<double, std::milli>(t_rng_end - t_rng_start).count();

    // Then: time ONLY the MD mechanics (force compute + integration, no RNG)
    auto t_md_start = std::chrono::steady_clock::now();
    for (long s = 0; s < n_steps; ++s) {
        md.step_no_rng();   // identical to md.step but skips gauss_unit() calls
    }
    auto t_md_end = std::chrono::steady_clock::now();
    md_time_ms = std::chrono::duration<double, std::milli>(t_md_end - t_md_start).count();
    // ------------------------------------------------------------------------

    // Full (interleaved) production for diagnostics, also seed sum_KE
    auto t0 = std::chrono::steady_clock::now();
    double sum_KE = 0, sum_PE = 0, sum_T = 0;
    long   measure_every = 50;
    long   measured = 0;
    for (long s = 0; s < n_steps; ++s) {
        md.step();
        if (s % measure_every == 0) {
            md.update_rdf();
            sum_KE += md.kinetic_energy();
            sum_PE += md.potential_energy();
            sum_T  += md.instantaneous_T();
            ++measured;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    md.normalise_rdf(measured);

    char rdf_path[256];
    std::snprintf(rdf_path, sizeof(rdf_path), "data/rdf_%s.csv", name.c_str());
    std::FILE* frdf = std::fopen(rdf_path, "w");
    if (frdf) {
        std::fprintf(frdf, "r,g_r\n");
        for (int b = 0; b < md.g_bins; ++b) {
            double r = (b + 0.5) * md.g_dr;
            std::fprintf(frdf, "%.5f,%.6f\n", r, md.g_r[b]);
        }
        std::fclose(frdf);
    }

    double peak_r = 0, peak_v = 0;
    for (int b = 5; b < md.g_bins - 1; ++b) {
        if (md.g_r[b] > peak_v) { peak_v = md.g_r[b]; peak_r = (b + 0.5) * md.g_dr; }
    }

    Result r;
    r.name           = name;
    r.wall_time_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.rng_time_ms    = rng_time_ms;
    r.md_time_ms     = md_time_ms;
    r.mean_KE        = sum_KE / measured;
    r.mean_PE        = sum_PE / measured;
    r.mean_T         = sum_T  / measured;
    r.first_rdf_peak = peak_r;
    r.first_rdf_val  = peak_v;
    r.samples        = n_steps * 6 * N;
    return r;
}

int main() {
    const int    N        = MD_N;
    const double L        = MD_L;
    const long   n_steps  = 50000;

    zgprng::seed_stream(20260704u);
    std::vector<Result> results;

    std::printf("\n=== End-to-end LJ-MD benchmark (Langevin thermostat) ===\n");
    std::printf("    N = %d particles, box = %.2f LJ units (rho ~ 0.85, liquid)\n", N, L);
    std::printf("    T = 1.0, gamma = 1.0, dt = 0.005, rcut = 2.5 sigma\n");
    std::printf("    %ld steps after %d warmup, 6N = %d Gaussian samples / step\n",
                n_steps, 5000, 6 * N);
    std::printf("    Total Gaussian samples per generator: %.2e\n",
                (double)(n_steps * 6 * N));

    for (const auto& [name, gen] : std::vector<std::pair<std::string, std::function<double()>>>{
            {"marsaglia",  marsaglia},
            {"box_muller", box_muller},
            {"zgauss",     zgauss},
            {"zgauss8",    zgauss8},
            {"wallace",    wallace},
            {"ziggurat",   ziggurat}}) {
        std::printf("\n  running %s ...\n", name.c_str());
        zgprng::seed_stream(20260704u);
        Result r = run_one(name, gen, N, n_steps);
        std::printf("    wall: %.1f ms (RNG %.1f ms / MD %.1f ms), samples/sec: %.2e\n",
                    r.wall_time_ms, r.rng_time_ms, r.md_time_ms,
                    r.samples / r.wall_time_ms * 1e-3);
        std::printf("    <KE> = %.4f, <PE> = %.4f, <T> = %.4f\n",
                    r.mean_KE, r.mean_PE, r.mean_T);
        std::printf("    g(r) first peak: r = %.3f, g = %.3f\n",
                    r.first_rdf_peak, r.first_rdf_val);
        results.push_back(r);
    }

    std::printf("\n=== Summary ===\n");
    std::printf("%-12s %10s %10s %10s %10s %10s %10s %10s %10s %10s\n",
                "Generator", "wall_ms", "rng_ms", "md_ms",
                "samples/s", "<KE>", "<PE>", "<T>",
                "rdf_peak_r", "rdf_val");
    std::printf("%-12s %10s %10s %10s %10s %10s %10s %10s %10s %10s\n",
                "----------", "----------", "----------", "----------",
                "----------", "----------", "----------", "----------",
                "----------", "----------");
    double best_ms = results[0].wall_time_ms;
    for (const auto& r : results) if (r.wall_time_ms < best_ms) best_ms = r.wall_time_ms;
    for (const auto& r : results) {
        std::printf("%-12s %10.1f %10.1f %10.1f %12.2e %10.4f %10.4f %10.4f %10.3f %10.3f  (%5.2fx)\n",
                    r.name.c_str(),
                    r.wall_time_ms,
                    r.rng_time_ms,
                    r.md_time_ms,
                    r.samples / r.wall_time_ms * 1e-3,
                    r.mean_KE, r.mean_PE, r.mean_T,
                    r.first_rdf_peak, r.first_rdf_val,
                    r.wall_time_ms / best_ms);
    }

    std::FILE* fs = std::fopen("data/md_summary.csv", "w");
    if (fs) {
        std::fprintf(fs, "generator,wall_ms,rng_ms,md_ms,samples_per_s,KE,PE,T,rdf_peak_r,rdf_peak_v,speedup\n");
        for (const auto& r : results) {
            std::fprintf(fs, "%s,%.2f,%.2f,%.2f,%.4e,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                         r.name.c_str(), r.wall_time_ms,
                         r.rng_time_ms, r.md_time_ms,
                         r.samples / r.wall_time_ms * 1e-3,
                         r.mean_KE, r.mean_PE, r.mean_T,
                         r.first_rdf_peak, r.first_rdf_val,
                         r.wall_time_ms / best_ms);
        }
        std::fclose(fs);
    }
    return 0;
}