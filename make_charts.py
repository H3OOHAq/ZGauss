# -*- coding: utf-8 -*-
"""Make all figures for the ZGauss paper.

Inputs:  data/*.csv   produced by zg_data.cu
Outputs: figures/*.pdf  for LaTeX \\includegraphics
         figures/*.png  for quick visual inspection

All charts are vector PDFs at 150 dpi. matplotlib only -- no scipy.
"""

import os
from statistics import NormalDist
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

DATA_DIR   = "data"
FIG_DIR    = "figures"
GENERATORS = ["marsaglia", "box_muller", "zgauss", "zgauss8", "wallace"]
DISPLAY    = {"marsaglia":  "Marsaglia",
              "box_muller": "Box–Muller",
              "zgauss":     "ZGauss",
              "zgauss8":    "ZGauss8",
              "wallace":    "Wallace",
              "ziggurat":   "Ziggurat"}
COLOURS    = {"marsaglia":  "#1f77b4",
              "box_muller": "#ff7f0e",
              "zgauss":     "#2ca02c",
              "zgauss8":    "#9467bd",
              "wallace":    "#d62728",
              "ziggurat":   "#8c564b"}

plt.rcParams.update({
    "figure.dpi":       110,
    "savefig.dpi":      180,
    "font.family":      "serif",
    "font.size":        10,
    "axes.titlesize":   11,
    "axes.labelsize":   10,
    "legend.fontsize":  9,
    "legend.frameon":   False,
    "lines.linewidth":  1.3,
    "axes.spines.top":  False,
    "axes.spines.right":False,
})
os.makedirs(FIG_DIR, exist_ok=True)

# ----------------------------------------------------------------------------
#  Exact inverse normal CDF via Python's stdlib statistics.NormalDist (no scipy)
# ----------------------------------------------------------------------------
_STD_NORMAL = NormalDist(0.0, 1.0)
def norm_ppf(p):
    return np.array([_STD_NORMAL.inv_cdf(float(x)) for x in p], dtype=float)

def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf / .png")


# ============================================================================
#  Figure 1 -- histogram + theoretical PDF, 2x2 subplots
# ============================================================================
def fig_histogram():
    rows = np.loadtxt(os.path.join(DATA_DIR, "histograms.csv"),
                      delimiter=",", comments="#", skiprows=1)
    centres = rows[:, 0]
    counts  = {g: rows[:, i + 1] for i, g in enumerate(GENERATORS)}
    bin_w   = centres[1] - centres[0]
    n_total = 1_000_000
    densities = {g: counts[g] / (n_total * bin_w) for g in GENERATORS}
    pdf_ref   = np.exp(-0.5 * centres**2) / np.sqrt(2 * np.pi)

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.6), sharex=True, sharey=True)
    for ax, g in zip(axes.ravel(), GENERATORS):
        ax.bar(centres, densities[g], width=bin_w * 0.95,
               color=COLOURS[g], alpha=0.45, edgecolor="none", label="empirical")
        ax.plot(centres, pdf_ref, "k-", lw=1.6, label=r"$\mathcal{N}(0,1)$")
        ax.set_xlim(-5, 5)
        ax.set_ylim(0, 0.46)
        ax.set_title(DISPLAY[g])
        ax.set_xlabel("sample value $x$")
        ax.set_ylabel("density")
        ax.legend(loc="upper right")
    # Hide the unused 6th panel
    for ax in axes.ravel()[len(GENERATORS):]:
        ax.set_visible(False)
    fig.suptitle(r"Empirical histogram vs. theoretical $\mathcal{N}(0,1)$  "
                 r"( $N = 10^6$ per generator, RTX 4060 )", y=1.00, fontsize=11)
    fig.tight_layout()
    save(fig, "histogram")


# ============================================================================
#  Figure 2 -- Q-Q plot
# ============================================================================
def fig_qq():
    rows = np.loadtxt(os.path.join(DATA_DIR, "qq_samples.csv"),
                      delimiter=",", skiprows=1)
    n_keep    = rows.shape[0]
    n_samples = 1_000_000
    # Match zg_data.cu: idx = (long)((double)k * (n_samples - 1) / (n_keep - 1))
    k_arr     = np.arange(n_keep, dtype=float)
    idx_arr   = np.floor(k_arr * (n_samples - 1) / (n_keep - 1))
    p_grid    = (idx_arr + 0.5) / n_samples
    theo_q    = norm_ppf(p_grid)

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    lim = 0
    for g in GENERATORS:
        y = rows[:, GENERATORS.index(g) + 1]
        ax.plot(theo_q, y, ".", color=COLOURS[g], markersize=2.0,
                alpha=0.55, label=DISPLAY[g])
        lim = max(lim, abs(y.max()), abs(y.min()), abs(theo_q.max()), abs(theo_q.min()))
    lim *= 1.04
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.9, label=r"$y = x$")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"theoretical quantile  $\Phi^{-1}(p)$")
    ax.set_ylabel(r"empirical quantile  $\hat F^{-1}(p)$")
    ax.set_title(f"Normal Q–Q plot  ( $N = 10^6$, $n_\\mathrm{{keep}} = {n_keep}$ )")
    ax.legend(loc="upper left")
    ax.set_aspect("equal")
    fig.tight_layout()
    save(fig, "qq_plot")


# ============================================================================
#  Figure 3 -- convergence of moments with N
# ============================================================================
def fig_convergence():
    rows = np.loadtxt(os.path.join(DATA_DIR, "moments_vs_n.csv"),
                      delimiter=",", skiprows=1, usecols=range(1, 6))
    gen_names = np.loadtxt(os.path.join(DATA_DIR, "moments_vs_n.csv"),
                           delimiter=",", skiprows=1, usecols=[0], dtype=str)
    by_gen = {g: [] for g in GENERATORS}
    for name, r in zip(gen_names, rows):
        by_gen[name].append(r)
    for g in GENERATORS:
        by_gen[g] = np.array(by_gen[g])   # rows: [N, mean, sd, skew, kurt]

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6), sharex=True)
    moment_specs = [
        ("mean",                0, "sample mean",          0.0),
        ("stddev",              1, "sample std. dev.",    1.0),
        ("skewness",            2, "sample skewness",      0.0),
        ("excess kurtosis",     3, "sample excess kurt.",  0.0),
    ]
    for ax, (name, col, ylab, ref) in zip(axes.ravel(), moment_specs):
        for g in GENERATORS:
            data = by_gen[g]
            ax.plot(data[:, 0], data[:, col + 1], "o-",
                    color=COLOURS[g], label=DISPLAY[g],
                    markersize=4.5, lw=1.2)
        ax.axhline(ref, color="k", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("sample size  $N$")
        ax.set_ylabel(ylab)
        ax.set_title(name)
        ax.set_xlim(80, 2e6)
        # Tighter y-range for kurtosis (Wallace has noticeable wobble at small N)
        if name == "stddev":
            ax.set_ylim(0.85, 1.15)
        elif name == "excess kurtosis":
            ax.set_ylim(-2.0, 1.0)
        elif name == "skewness":
            ax.set_ylim(-0.5, 0.8)
        elif name == "mean":
            ax.set_ylim(-0.15, 0.15)
    axes.ravel()[0].legend(loc="upper right", ncol=1, fontsize=8)
    fig.suptitle("Convergence of sample moments  (single GPU run per $(N, \\text{generator})$)",
                 y=1.00, fontsize=11)
    fig.tight_layout()
    save(fig, "convergence")


# ============================================================================
#  Figure 4 -- autocorrelation up to lag 64
# ============================================================================
def fig_autocorr():
    rows = np.loadtxt(os.path.join(DATA_DIR, "autocorr.csv"),
                      delimiter=",", skiprows=1)
    lag   = rows[:, 0]
    rho   = {g: rows[:, i + 1] for i, g in enumerate(GENERATORS)}

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.2), sharex=True, sharey=True)
    band = 1.96 / np.sqrt(1_000_000)

    for ax, g in zip(axes.ravel(), GENERATORS):
        # Shaded noise band first (so the line draws on top)
        ax.fill_between(lag, -band, band, color="#888", alpha=0.18, lw=0)
        # Single clean line, no markers
        ax.plot(lag, rho[g], "-", color=COLOURS[g], lw=0.9)
        ax.axhline(0, color="k", lw=0.4)
        ax.set_xlim(0, 64)
        # The old +-6e-3 scale was chosen when Wallace's lag-1 rho was +0.513
        # and the four polar generators reached 2.3e-2.  With the seeding fix
        # every |rho| is below 3e-3, so +-6e-3 squeezed the +-1.96/sqrt(N) band
        # into a third of the panel and hid the exceedances entirely.
        ax.set_ylim(-0.004, 0.004)
        max_abs = float(np.max(np.abs(rho[g][1:])))   # skip lag 0 (= 1.0)
        ax.set_title(f"{DISPLAY[g]}    (max $|\\hat\\rho|$ = {max_abs:.2e})",
                     fontsize=10)

    # Axis labels on outer edges only
    for ax, label in zip(axes[:, 0], [""] * 2):
        ax.set_ylabel(r"$\hat\rho(k)$")
    for ax in axes[-1, :]:
        ax.set_xlabel("lag  $k$")
    axes[0, 0].set_ylabel(r"$\hat\rho(k)$")
    axes[1, 0].set_ylabel(r"$\hat\rho(k)$")
    # The grid is 2x3 for five generators; hide the spare panel rather than
    # leaving an empty frame with ticks and a stray "lag k" label.
    axes.ravel()[len(GENERATORS)].axis("off")

    # One shared legend above the panels
    handles = [Line2D([0], [0], color=COLOURS[g], lw=1.2, label=DISPLAY[g])
               for g in GENERATORS]
    handles.append(plt.Rectangle((0, 0), 1, 1, fc="#888", alpha=0.18,
                                 label=r"$\pm 1.96/\sqrt{N}$ band ($N=10^6$)"))
    fig.legend(handles=handles, loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=9)

    fig.suptitle("Sample autocorrelation $\\hat\\rho(k)$ by generator  "
                 "( $N = 10^6$ per generator, $k = 0, \\ldots, 64$ )",
                 y=1.07, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, "autocorr")


# ============================================================================
#  Figure 5 -- performance comparison (CPU + GPU)
#
#  CPU data are the median numbers from zg.cpp Table 2 (Intel i5-10200H).
#  GPU data are read straight from bench_gpu_scaling.csv (RTX 4060).
# ============================================================================
def fig_performance():
    # Panel (b) plots the SAME numbers as Tables 3 and 4 of the paper, so the
    # figure can never drift from the tables.  Both come from the interleaved
    # sweeps (every trial visits every generator once), not from the
    # block-ordered zg_data.cu scaling run that feeds panel (a).
    cpu_ns_per_call = {  # Intel i5-10200H, N = 1e8, median of 15 interleaved trials
        "marsaglia":   10.34,
        "box_muller":  14.59,
        "zgauss":      11.19,
        "zgauss8":     14.79,
        "wallace":      5.54,
        "ziggurat":     4.95,
    }
    gpu_ns_per_call = {  # RTX 4060, N = 1e10, median of 15 interleaved trials,
                          # SM clock locked at 2400 MHz; data/bench_gpu_fastmath.csv
        "marsaglia":   0.0193,
        "box_muller":  0.0186,
        "zgauss":      0.0191,
        "zgauss8":     0.0191,
        "wallace":     0.0186,
    }
    cpu_msamples_per_sec = {g: (1e3 / v) for g, v in cpu_ns_per_call.items() if v}

    gpu = np.loadtxt(os.path.join(DATA_DIR, "bench_gpu_scaling.csv"),
                     delimiter=",", skiprows=1, usecols=range(1, 3))
    gen_names = np.loadtxt(os.path.join(DATA_DIR, "bench_gpu_scaling.csv"),
                           delimiter=",", skiprows=1, usecols=[0], dtype=str)
    # gpu rows: [N, ns_per_call]
    gpu_Ns        = sorted(set(int(r[0]) for r in gpu))
    gpu_msamples  = {g: [] for g in GENERATORS}
    for g in GENERATORS:
        for n, r in zip(gen_names, gpu):
            if n == g:
                gpu_msamples[g].append(1e3 / r[1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 4.4))

    # ----- Panel A: throughput vs N on GPU (log-log) -----
    ax1.set_title("(a)  GPU throughput vs. sample size")
    # Below N ~ 6e6 the 4N-byte output buffer (24 MB at N = 6e6) fits in the
    # RTX 4060's 24 MB L2 cache, so those points measure an L2-resident store
    # rather than DRAM write traffic and are not comparable with the rest of
    # the curve.  Shade them instead of letting the spike read as a speedup.
    ax1.axvspan(8e5, 6e6, color="0.85", alpha=0.55, zorder=0)
    ax1.text(1.05e6, 4.6e5, "output fits in\n24 MB L2 cache",
             ha="left", va="top", fontsize=7.5, color="0.2",
             bbox=dict(facecolor="white", edgecolor="0.7", lw=0.5,
                       alpha=0.85, pad=1.5))
    for g in GENERATORS:
        # gpu_msamples already holds MSamples/s (= 1e3 / ns_per_call); inverting
        # it a second time here is what used to make this panel plot ns/call
        # under an "MSamples / s" axis label.
        ys = gpu_msamples[g]
        ax1.plot(gpu_Ns, ys, "o-", color=COLOURS[g], label=DISPLAY[g],
                 markersize=5, lw=1.3)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("sample size  $N$")
    ax1.set_ylabel("MSamples / s")
    ax1.set_xlim(8e5, 1.5e8)
    ax1.set_ylim(3.0e4, 5.0e5)
    ax1.grid(True, which="both", ls=":", lw=0.5, color="grey", alpha=0.5)
    ax1.legend(loc="best", fontsize=8)

    # ----- Panel B: side-by-side bar chart, Table 3 (CPU) vs Table 4 (GPU) -----
    # The ziggurat baseline was measured on the CPU only, so it gets a CPU bar
    # and no GPU bar instead of being dropped from the panel.
    panel_b  = GENERATORS + ["ziggurat"]
    cpu_vals = [cpu_ns_per_call[g] for g in panel_b]
    gpu_vals = [gpu_ns_per_call[g] for g in GENERATORS]

    x  = np.arange(len(panel_b))
    xg = np.array([panel_b.index(g) for g in GENERATORS], dtype=float)
    w = 0.38
    bars_gpu = ax2.bar(xg + w/2, gpu_vals, w, color=[COLOURS[g] for g in GENERATORS],
                       edgecolor="black", linewidth=0.6,
                       label="GPU @ $N=10^{10}$ (RTX 4060)")
    bars_cpu = ax2.bar(x - w/2, cpu_vals, w, color="#aec7e8",
                       edgecolor="#1f77b4", linewidth=0.6,
                       label="CPU @ $N=10^{8}$ (i5-10200H)")
    for b in bars_cpu:
        b.set_hatch("//")
    ax2.set_xticks(x)
    ax2.set_xticklabels([DISPLAY[g] for g in panel_b], rotation=20,
                        ha="right", fontsize=8)
    ax2.annotate("CPU only", xy=(x[-1] + w/2, cpu_vals[-1]), xytext=(0, 8),
                 textcoords="offset points", ha="center", fontsize=7,
                 color="0.3")
    ax2.set_ylabel("ns / call")
    ax2.set_title(r"(b)  ns / call: CPU ($N=10^8$) vs GPU ($N=10^{10}$)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.008, 120)
    ax2.grid(True, axis="y", ls=":", lw=0.5, color="grey", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white", edgecolor="0.8")
    fig.tight_layout()
    save(fig, "performance")


# ============================================================================
#  Figure 6 -- geometric figure of the hexagon rejection region
# ============================================================================
def fig_hexagon_geometry():
    # The regular hexagon H = {(x, y) : sqrt(3)|x| + |y| <= 2}
    # has six vertices V_k = (2/sqrt(3)) (cos(k pi/3), sin(k pi/3)).
    SQRT3_INV = 1.0 / np.sqrt(3.0)
    V = np.array([(2.0 * SQRT3_INV) * np.array([np.cos(k * np.pi/3),
                                                 np.sin(k * np.pi/3)])
                  for k in range(6)])
    # Three rhombi connecting the centre (origin) to alternating pairs of vertices.
    rhombi = [(V[0], V[1], V[2]), (V[2], V[3], V[4]), (V[4], V[5], V[0])]

    fig, ax = plt.subplots(figsize=(5.6, 5.2))

    # Hexagon outline
    hex_patch = Polygon(V, closed=True, fill=False, edgecolor="black", lw=2.0)
    ax.add_patch(hex_patch)

    # Three rhombi, shaded
    rhombus_colours = ["#cce5ff", "#ffe5cc", "#ccffcc"]
    rhombus_labels  = [r"$R_0$ (upper-right)", r"$R_1$ (left)",
                       r"$R_2$ (lower-right)"]
    for tri, fill, lab in zip(rhombi, rhombus_colours, rhombus_labels):
        patch = Polygon([(0, 0), tri[0], tri[1], tri[2]],
                        closed=True, facecolor=fill,
                        edgecolor="#666666", lw=0.7, alpha=0.85, label=lab)
        ax.add_patch(patch)

    # Inscribed unit disk
    disk = Circle((0, 0), 1.0, fill=True, facecolor="#ffd9d9",
                  edgecolor="#aa3333", lw=1.4, alpha=0.55,
                  label="acceptance region")
    ax.add_patch(disk)

    # Vertex labels (V0, V2, V4 are the "outer" rhombus corners)
    v_offsets = [
        (8, 2),     # V0 (right)
        (4, 7),     # V1 (upper-right)
        (-4, 7),    # V2 (upper-left)
        (-12, 2),   # V3 (left)
        (8, -12),   # V4 (lower-left, nudged right to clear legend)
        (4, -14),   # V5 (lower-right)
    ]
    for k, (v, off) in enumerate(zip(V, v_offsets)):
        ax.annotate(f"$V_{{{k}}}$", v, textcoords="offset points",
                    xytext=off, ha="center", fontsize=9, color="black")

    # Centre label
    ax.annotate("$O$", (0, 0), textcoords="offset points",
                xytext=(-10, -14), fontsize=11)

    # Disk axis-cross marker
    ax.axhline(0, color="#aa3333", lw=0.5, alpha=0.6)
    ax.axvline(0, color="#aa3333", lw=0.5, alpha=0.6)

    # A polar-Marsaglia-square for reference (dotted)
    sq = Polygon(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]),
                 closed=True, fill=False, edgecolor="grey",
                 lw=1.2, ls=(0, (4, 3)), label="Marsaglia square  $[-1, 1]^2$")
    ax.add_patch(sq)

    # Acceptance-rate annotation
    ax.text(0.02, 0.98,
            r"$\dfrac{\pi}{2\sqrt{3}} = \dfrac{\pi\sqrt{3}}{6} \approx 0.907$",
            transform=ax.transAxes, ha="left", va="top", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                      edgecolor="#888", lw=0.8))

    ax.set_xlim(-1.62, 1.62)
    ax.set_ylim(-1.78, 1.58)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title("ZGauss proposal region: hexagon $H$ = three rhombi $\\supset$ inscribed unit disk")
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="0.8")
    fig.tight_layout()
    save(fig, "hexagon_geometry")


# ============================================================================
if __name__ == "__main__":
    print("=== Figure 1: histogram ===")
    fig_histogram()
    print("=== Figure 2: Q-Q plot ===")
    fig_qq()
    print("=== Figure 3: convergence ===")
    fig_convergence()
    print("=== Figure 4: autocorrelation ===")
    fig_autocorr()
    print("=== Figure 5: performance ===")
    fig_performance()
    print("=== Figure 6: hexagon geometry ===")
    fig_hexagon_geometry()
    print("Done.")