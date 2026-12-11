"""Derive, verify and emit the ziggurat tables used by zg.cpp / md_lj.cpp.

Why derive instead of copying published constants
-------------------------------------------------
The tables of Marsaglia & Tsang (2000) and of the widely circulated
`zig.c` / JSS listings were NOT reproduced from memory here.  The recalled
details were mutually inconsistent (a "128-layer" label attached to
constants that require 256 equal-area bands, and a `wn[0] = q/m1` entry
that cannot coexist with `kn[1] = 0`).  A silently wrong table would show
up only as a small, hard-to-see statistical bias, so the construction is
re-derived from scratch below and then checked numerically.  The derived
R and V are printed next to the classical published values; they agree to
all printed digits, which is an independent confirmation that the
derivation is the classical one and not a look-alike.

Construction (equal-area horizontal bands)
------------------------------------------
  f(x) = exp(-x^2/2)                       unnormalised, area sqrt(2 pi)
  Y_0 = 0 < Y_1 < ... < Y_N = 1            band boundaries
  band i  = [-W_i, W_i] x [Y_i, Y_{i+1}]
  W_i     = f^{-1}(Y_i) = sqrt(-2 ln Y_i)  for i >= 1
  W_0     = X_0                             base band, see below
  W_N     = 0

The corner of band i that touches the density is its BOTTOM-right one,
(W_i, Y_i): for y in the band, f^{-1}(y) <= W_i, so the band contains the
density slice and the excess is the "wedge" removed by the test y < f(x).
The sub-rectangle |x| <= W_{i+1} is entirely under the curve (its widest
density width is at the top of the band, f^{-1}(Y_{i+1}) = W_{i+1}), so it
is accepted with no density test -- that is the fast path.

Band 0 is special because W_0 would be infinite.  It uses the rectangle
[-X_0, X_0] x [0, Y_1]; the part |x| > R = W_1 is handed to the exact
Marsaglia tail sampler.  Area preservation of that substitution is

    2 (X_0 - R) Y_1 = 2 int_R^inf f(x) dx                     (condition a)

which, with the base band required to have the same area as every other
band, gives

    A = 2 X_0 Y_1 = 2 R f(R) + 2 int_R^inf f,   V = A/2 = R f(R) + int_R^inf f

Every band then has area A = 2V, so drawing the band index uniformly is an
area-uniform choice.  R is fixed by requiring the recursion

    Y_{i+1} = Y_i + A / (2 W_i) = Y_i + V / W_i                (condition b)

to reach Y_N = 1 in exactly N steps -- i.e. the top band also has area A.
Condition (b) is solved by bisection on R, not by counting bands: the band
count is a step function of R and clamping the overshoot would silently
make the top band a different area.

Bit split used by the C++ fast path
-----------------------------------
One 32-bit word per sample: the top 8 bits are the band index, the low 24
bits are a signed magnitude s in [-2^23, 2^23), and x = s * wn[i] with
wn[i] = W_i / 2^23.  The fast-path test is the integer compare
|s| <= kn[i] with kn[i] = floor(W_{i+1}/W_i * 2^23), which is a subset of
the exact condition |x| <= W_{i+1} (floor rounds down), so the fast path
can never accept a point outside the density.
"""
import math
import numpy as np

N = 256
SCALE = 1 << 23                      # 24-bit signed magnitude
TOTAL = math.sqrt(2 * math.pi)       # full density area
HALF = 0.5 * TOTAL                   # half-plane density area


def f(x):
    return math.exp(-0.5 * x * x)


def tail_area(R):
    """2 * int_R^inf exp(-x^2/2) dx  (both signs)."""
    return math.sqrt(2 * math.pi) * math.erfc(R / math.sqrt(2))


def V_of(R):
    """Half-band area: V = R f(R) + int_R^inf f."""
    return R * f(R) + 0.5 * tail_area(R)


def residual(R, n=N):
    """Continuous, monotone-decreasing residual of condition (b).

    Returns Y_n - 1 when the recursion has not reached the peak after n
    steps, and a positive value when it crosses the peak earlier.  Both
    branches meet at 0 when Y_n == 1 exactly, so bisection is well posed.
    """
    V = V_of(R)
    y = f(R)                                   # Y_1
    for i in range(1, n):                      # produces Y_2 .. Y_n
        if y >= 1.0:
            return (y - 1.0) + (n - i)         # crossed too early
        y = y + V / math.sqrt(-2.0 * math.log(y))
    return y - 1.0


def solve_R(n=N, lo=3.0, hi=4.0):
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if residual(mid, n) > 0.0:
            lo = mid                          # too many steps -> raise R
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build(R, n=N):
    V = V_of(R)
    Y = [0.0, f(R)]                            # Y_0, Y_1
    W = [None, R]                              # W_0 is X_0, filled below
    for i in range(1, n):
        Y.append(Y[i] + V / W[i])
        W.append(math.sqrt(-2.0 * math.log(Y[i + 1])) if Y[i + 1] < 1.0 else 0.0)
    Y[n] = 1.0
    W[n] = 0.0
    X0 = V / Y[1]
    W[0] = X0
    return V, Y, W, X0


# ---------------------------------------------------------------------------
#  Monte-Carlo validation of the table + the exact algorithm (numpy PRNG).
# ---------------------------------------------------------------------------
def phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def quantile(p):
    """Phi^{-1}(p) by bisection on math.erf."""
    lo, hi = -8.0, 8.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def structural_checks(V, Y, W, X0, R):
    """Assert the properties the fast path and the area argument rely on."""
    kn = [int(math.floor(W[i + 1] / W[i] * SCALE)) for i in range(N)]
    assert Y[0] == 0.0 and Y[N] == 1.0
    assert all(Y[i] < Y[i + 1] for i in range(N)), "band boundaries not increasing"
    assert all(W[i] > W[i + 1] for i in range(N)), "band widths not decreasing"
    worst = 0.0
    for i in range(N):
        # Narrowest density half-width inside band i is f^{-1}(Y_{i+1}); the
        # fast path must stay inside it.  kn uses floor, so it always does.
        narrow = math.sqrt(-2.0 * math.log(Y[i + 1])) if Y[i + 1] < 1.0 else 0.0
        fast_halfwidth = kn[i] / SCALE * W[i]
        assert fast_halfwidth <= narrow + 1e-15, (i, fast_halfwidth, narrow)
        worst = max(worst, (narrow - fast_halfwidth) / W[i])
    assert abs(2 * (X0 - R) * Y[1] - tail_area(R)) < 1e-15, "condition (a)"
    for i in range(N):
        area = 2 * W[i] * (Y[i + 1] - Y[i])
        assert abs(area - 2 * V) < 1e-11 * 2 * V, (i, area, 2 * V)
    assert abs(N * 2 * V - TOTAL) / TOTAL < 0.01, "ziggurat does not cover density"
    return worst


def mc_validate(V, Y, W, X0, R, attempts=4_000_000, seed=20260704):
    rng = np.random.default_rng(seed)
    wn = np.array([W[i] / SCALE for i in range(N)])
    kn = np.array([int(math.floor(W[i + 1] / W[i] * SCALE)) for i in range(N)])
    yn = np.array(Y)

    idx = rng.integers(0, N, attempts)
    s = rng.integers(-SCALE, SCALE, attempts)
    a = np.abs(s)
    fast = a <= kn[idx]
    x = s * wn[idx]

    wedge = (~fast) & (idx > 0)
    y = yn[idx] + rng.random(attempts) * (yn[idx + 1] - yn[idx])
    acc = fast | (wedge & (y < np.exp(-0.5 * x * x)))

    # base-band overflow -> exact Marsaglia tail sampler
    tail_mask = (~fast) & (idx == 0)
    n_tail = int(tail_mask.sum())
    tail_vals = np.empty(n_tail)
    tail_sign = np.sign(s[tail_mask])
    done = np.zeros(n_tail, dtype=bool)
    while not done.all():
        k = int((~done).sum())
        u1 = rng.random(k)
        u2 = rng.random(k)
        u1 = np.where(u1 <= 0.0, 1e-7, u1)
        u2 = np.where(u2 <= 0.0, 1e-7, u2)
        off = -np.log(u1) / R
        ok = 2.0 * (-np.log(u2)) >= off * off
        pos = np.flatnonzero(~done)[:k]
        sel = pos[ok]
        tail_vals[sel] = tail_sign[sel] * (R + off[ok])
        done[sel] = True
    acc |= tail_mask

    # Accepted samples, with the base-band overflow attempts replaced by the
    # tail sampler's output.  The replacement must happen at the positions the
    # tail attempts occupy in the accepted array, not at its end.
    out = x[acc].copy()
    acc_idx = np.flatnonzero(acc)
    out[np.searchsorted(acc_idx, np.flatnonzero(tail_mask))] = tail_vals

    m = out.size
    mean = out.mean()
    var = out.var(ddof=1)
    z = (out - mean) / math.sqrt(var)
    skew = float((z ** 3).mean())
    kurt = float((z ** 4).mean())

    # equiprobable-bin chi-square against the exact normal CDF
    nb = 1000
    edges = np.array([quantile(k / nb) for k in range(nb + 1)])
    edges[0], edges[-1] = -np.inf, np.inf
    counts = np.histogram(out, bins=edges)[0]
    expect = m / nb
    chi2 = float(((counts - expect) ** 2 / expect).sum())

    return dict(n=m, mean=mean, var=var, skew=skew, kurt=kurt,
                chi2=chi2, nbins=nb, n_tail=n_tail,
                n_fast=int(fast.sum()), n_wedge=int((wedge & acc).sum()))


if __name__ == "__main__":
    R = solve_R(N)
    V, Y, W, X0 = build(R, N)

    print(f"R      = {R!r}")
    print(f"V      = {V!r}      (half-band area)")
    print(f"A=2V   = {2*V!r}    (full-band area)")
    print(f"X_0    = {X0!r}")
    print(f"Y_1    = {Y[1]!r}   = f(R)")
    print(f"bands  = {N}")
    print(f"residual(R) = {residual(R):.3e}   (condition b, must be ~0)")
    print()
    print("classical published constants for comparison:")
    print("  R = 3.6541528853610088   V = 0.00492867323399")
    print(f"  derived R matches: {abs(R - 3.6541528853610088) < 1e-12}")
    print(f"  derived V matches: {abs(V - 0.00492867323399) < 1e-13}")
    print()

    areas = [2 * W[i] * (Y[i + 1] - Y[i]) for i in range(N)]
    spread = max(abs(a - 2 * V) / (2 * V) for a in areas)
    print(f"band areas all equal to A: max rel. deviation = {spread:.3e}")
    print(f"N*A            = {N * 2 * V:.12f}")
    print(f"density area   = {TOTAL:.12f}")
    print(f"excess         = {(N * 2 * V) / TOTAL - 1.0:.6%}")
    print(f"tail area      = {tail_area(R):.6e}   2(X0-R)Y1 = {2*(X0-R)*Y[1]:.6e}"
          "   (condition a)")
    slack = structural_checks(V, Y, W, X0, R)
    print(f"structural checks passed (fast path slack vs exact bound: "
          f"{slack:.3e} of W_i)")
    print()

    p_fast = sum(W[i + 1] / W[i] for i in range(N)) / N   # includes band 0
    p_tail = (1.0 - R / X0) / N
    p_acc = TOTAL / (N * 2 * V)
    print(f"P(fast path)   = {p_fast:.6f}")
    print(f"P(wedge test)  = {1.0 - p_fast - p_tail:.6f}")
    print(f"P(tail)        = {p_tail:.6e}")
    print(f"P(accept)      = {p_acc:.6f}")
    print()

    ATTEMPTS = 4_000_000
    r = mc_validate(V, Y, W, X0, R, attempts=ATTEMPTS)
    print(f"Monte-Carlo, {r['n']} accepted samples "
          f"({r['n_fast']} fast, {r['n_wedge']} wedge, {r['n_tail']} tail):")
    print(f"  observed fast share = {r['n_fast']/ATTEMPTS:.6f}  (predicted {p_fast:.6f})")
    print(f"  observed tail share = {r['n_tail']/ATTEMPTS:.6e}  (predicted {p_tail:.6e})")
    print(f"  mean     = {r['mean']:+.6f}   (exact 0)")
    print(f"  variance = {r['var']:.6f}    (exact 1)")
    print(f"  skew     = {r['skew']:+.6f}   (exact 0)")
    print(f"  kurtosis = {r['kurt']:.6f}    (exact 3)")
    print(f"  chi2 over {r['nbins']} equiprobable bins = {r['chi2']:.1f} "
          f"(dof {r['nbins']-1}, expect {r['nbins']-1} +- {math.sqrt(2*(r['nbins']-1)):.0f})")
    print()

    # ---- emit the C++ header ---------------------------------------------
    wn = [W[i] / SCALE for i in range(N)]
    kn = [int(math.floor(W[i + 1] / W[i] * SCALE)) for i in range(N)]
    lines = []
    A = lines.append
    A("// ====================================================================")
    A("//  ziggurat_table.h -- GENERATED by make_ziggurat_tables.py, do not edit.")
    A("//")
    A("//  256-band equal-area ziggurat for f(x) = exp(-x^2/2), derived by")
    A("//  solving conditions (a) and (b) in make_ziggurat_tables.py and")
    A("//  verified there by Monte Carlo.  The derived constants reproduce the")
    A("//  classical published R and V, but they were re-derived, not copied.")
    A("//")
    A("//  Per sample one 32-bit word is consumed:")
    A("//      idx = w >> 24                      band index, 0..255")
    A("//      s   = signed 24-bit value from w   magnitude in [-2^23, 2^23)")
    A("//      x   = s * ZIG_WN[idx]              uniform in [-W_idx, W_idx)")
    A("//  Fast path: |s| <= ZIG_KN[idx]  <=>  |x| <= W_{idx+1}, i.e. the point")
    A("//  is certainly under the curve.  ZIG_KN[255] = 0 because W_256 = 0.")
    A("//")
    A(f"//  R   = {R!r}")
    A(f"//  V   = {V!r}   (half-band area; full band area A = 2V)")
    A(f"//  X_0 = {X0!r}   (base band half-width)")
    A(f"//  rejection probability of the whole method = "
      f"{(N * 2 * V) / TOTAL - 1.0:.6e}")
    A("// ====================================================================")
    A("#ifndef ZIGGURAT_TABLE_H")
    A("#define ZIGGURAT_TABLE_H")
    A("")
    A(f"static const int    ZIG_N = {N};")
    A(f"static const double ZIG_R = {R!r};")
    A("")
    A(f"static const double ZIG_WN[{N}] = {{")
    for i in range(0, N, 4):
        A("    " + ", ".join(repr(v) for v in wn[i:i + 4]) + ",")
    A("};")
    A("")
    A(f"static const int ZIG_KN[{N}] = {{")
    for i in range(0, N, 8):
        A("    " + ", ".join(str(v) for v in kn[i:i + 8]) + ",")
    A("};")
    A("")
    A(f"static const double ZIG_YN[{N + 1}] = {{")
    for i in range(0, N + 1, 4):
        A("    " + ", ".join(repr(v) for v in Y[i:i + 4]) + ",")
    A("};")
    A("")
    A("#endif  // ZIGGURAT_TABLE_H")
    with open("ziggurat_table.h", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote ziggurat_table.h  ({N} bands, {p_fast:.4f} fast-path share)")
