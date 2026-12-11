"""
make_langevin_chart.py — produce a 2-panel PDF/PNG figure for the FP64
overdamped Langevin double-well / Kramers escape GPU benchmark:

  Panel (a) -- End-to-end wall-clock time (ms, median of 11 interleaved trials)
               decomposed into physics integration (263.5 ms) vs. GRNG cost
               (86.2%–87.7%), with [min, max] error bars and speedup vs. Box–Muller.

  Panel (b) -- Equilibrium moments <x^2> and <x^4> compared against exact
               Boltzmann quadrature (0.87136 and 0.97136), plus Kramers MFPT
               annotated per generator.

Output: figures/langevin_kramers.pdf and figures/langevin_kramers.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG  = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

# ---------------------------------------------------------------------------
# Measured data (RTX 4060 Laptop, nvcc -O3 -arch=sm_89, IEEE-754 FP64,
# 98,304 trajectories x 50,000 steps = 4.915e9 normals/trial, 11 trials)
# ---------------------------------------------------------------------------
t_phys = 263.5

names = [
    "Box–Muller",
    "Marsaglia\n(async)",
    "ZGauss\n(async)",
    "ZGauss8\n(do-while)",
    "ZGauss8\n(async)",
]
med_ms = np.array([2023.1, 2131.6, 2143.4, 2028.5, 1911.0])
min_ms = np.array([1985.5, 2094.5, 2103.5, 2005.8, 1862.4])
max_ms = np.array([2058.7, 2155.0, 2169.2, 2056.9, 1923.2])

rng_ms   = med_ms - t_phys
rng_pct  = 100.0 * rng_ms / med_ms
vs_bm    = med_ms[0] / med_ms

x2_exact = 0.87136
x4_exact = 0.97136
x2_vals  = np.array([0.87246, 0.87156, 0.87149, 0.86995, 0.87098])
x4_vals  = np.array([0.97389, 0.97158, 0.97140, 0.96975, 0.97134])
mfpt     = np.array([31.117,  31.148,  31.348,  31.118,  31.233])

bar_colors = ["#2ca02c", "#1f77b4", "#d62728", "#b59ad4", "#7b4ea3"]

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.size":       9.5,
    "axes.labelsize":  10.5,
    "axes.titlesize":  10.5,
    "legend.fontsize": 8.5,
    "figure.dpi":      150,
})

fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.2, 4.3))

# Panel (a): Stacked bar chart (physics + GRNG) with [min, max] error bars
x = np.arange(len(names))
w = 0.56

axL.bar(x, np.full_like(med_ms, t_phys), width=w, color="#4d4d4d",
        alpha=0.85, label="Physics step (no RNG: 263.5 ms)")
axL.bar(x, rng_ms, bottom=t_phys, width=w, color=bar_colors,
        alpha=0.90, edgecolor="black", linewidth=0.5, label="GRNG overhead (86.2%–87.7%)")

yerr_low  = med_ms - min_ms
yerr_high = max_ms - med_ms
axL.errorbar(x, med_ms, yerr=[yerr_low, yerr_high], fmt="none",
             ecolor="black", elinewidth=1.1, capsize=3.5, zorder=5)

for i in range(len(names)):
    lbl = f"{med_ms[i]:.1f} ms\n({vs_bm[i]:.3f}×)"
    y_txt = max(max_ms[i] + 45, med_ms[0] + 45 if i == 4 else max_ms[i] + 45)
    axL.text(x[i], y_txt, lbl, ha="center", va="bottom",
             fontsize=8.0, fontweight=("bold" if i == 4 else "normal"))
    axL.text(x[i], t_phys + rng_ms[i] * 0.5, f"{rng_pct[i]:.1f}%",
             ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")

axL.axhline(med_ms[0], color="#2ca02c", linestyle="--", linewidth=0.9, alpha=0.65)
axL.set_xticks(x)
axL.set_xticklabels(names, fontsize=8.5)
axL.set_ylabel("End-to-end wall time (ms)")
axL.set_ylim(0, 2850)
axL.set_title("(a) FP64 Langevin wall time & GRNG share (11 trials)")
axL.grid(axis="y", linestyle=":", alpha=0.5)
axL.legend(loc="upper center", ncol=1, framealpha=0.95)

# Panel (b): Relative deviation of equilibrium moments (%) + MFPT annotation
rel_x2 = 100.0 * (x2_vals - x2_exact) / x2_exact
rel_x4 = 100.0 * (x4_vals - x4_exact) / x4_exact

bw = 0.34
axR.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="Exact Boltzmann equilibrium")
axR.bar(x - bw / 2, rel_x2, width=bw, color="#1f77b4", alpha=0.88,
        edgecolor="black", linewidth=0.4, label=r"$\langle x^2 \rangle$ (exact: 0.87136)")
axR.bar(x + bw / 2, rel_x4, width=bw, color="#ff7f0e", alpha=0.88,
        edgecolor="black", linewidth=0.4, label=r"$\langle x^4 \rangle$ (exact: 0.97136)")

for i in range(len(names)):
    axR.text(x[i], -0.44, f"MFPT\n{mfpt[i]:.2f}", ha="center", va="top",
             fontsize=7.8, color="#333333",
             bbox=dict(boxstyle="round,pad=0.2", fc="#f5f5f5", ec="#cccccc", lw=0.6))

axR.set_xticks(x)
axR.set_xticklabels(names, fontsize=8.5)
axR.set_ylabel("Relative deviation from Boltzmann exact (%)")
axR.set_ylim(-0.65, 0.55)
axR.set_title("(b) Equilibrium moment accuracy & Kramers MFPT")
axR.grid(axis="y", linestyle=":", alpha=0.5)
axR.legend(loc="upper right", framealpha=0.92)

fig.tight_layout()
for ext in ("pdf", "png"):
    out = os.path.join(FIG, f"langevin_kramers.{ext}")
    fig.savefig(out, bbox_inches="tight")
    print(f"Wrote {out}")
