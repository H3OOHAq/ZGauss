"""
make_rng_md_breakdown.py -- stacked-bar chart of RNG time vs MD time
for the LJ-MD benchmark, on both CPU and GPU.

Reads:
  data/md_summary.csv       (CPU)
  data/md_gpu_summary.csv   (GPU)

Produces:
  figures/rng_md_breakdown.pdf + .png

Two-panel stacked-bar chart:
  (a) Absolute time in ms (CPU panel: 0-20 s range; GPU panel: 0-3500 ms)
  (b) Fraction of wall time (RNG vs MD percentage) -- side-by-side
      CPU vs GPU per generator.
"""

import os
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG  = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)


def load(path):
    out = {}
    with open(path, "r") as f:
        for row in csv.DictReader(f):
            out[row["generator"]] = {
                "wall_ms": float(row["wall_ms"]),
                "rng_ms":  float(row["rng_ms"]),
                "md_ms":   float(row["md_ms"]),
            }
    return out


cpu = load(os.path.join(DATA, "md_summary.csv"))
gpu = load(os.path.join(DATA, "md_gpu_summary.csv"))

order  = ["marsaglia", "box_muller", "zgauss", "zgauss8", "wallace", "ziggurat"]
labels = ["Marsaglia", "Box–Muller", "ZGauss", "ZGauss8", "Wallace", "Ziggurat"]
colors = {
    "marsaglia":  "#1f77b4",
    "box_muller": "#2ca02c",
    "zgauss":     "#d62728",
    "zgauss8":    "#9467bd",
    "wallace":    "#ff7f0e",
    "ziggurat":   "#8c564b",
}
# The ziggurat was ported to the CPU only, so the GPU bars are drawn for the
# subset of generators that have a GPU measurement.
gpu_order = [g for g in order if g in gpu]


plt.rcParams.update({
    "font.size":       10,
    "axes.labelsize":  11,
    "axes.titlesize":  11,
    "legend.fontsize":  9,
    "figure.dpi":      110,
})

fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.0, 5.2))

x = np.arange(len(order))
xg = np.array([order.index(g) for g in gpu_order], dtype=float)
w = 0.36

# ---- (a) Absolute time, side-by-side CPU vs GPU ----------------------------
# CPU panel (light shades)
cpu_rng = [cpu[g]["rng_ms"] for g in order]
cpu_md  = [cpu[g]["md_ms"]  for g in order]
b1 = axL.bar(x - w/2, cpu_rng, w, color="#fee8c8", edgecolor="black", lw=0.4, hatch="..")
b2 = axL.bar(x - w/2, cpu_md,  w, bottom=cpu_rng, color="#a1d99b", edgecolor="black", lw=0.4, hatch="..")
for i in range(len(order)):
    total = cpu_rng[i] + cpu_md[i]
    axL.text(x[i] - w/2, total * 1.18, f"{total/1000:.1f}s", ha="center", va="bottom", fontsize=8)

# GPU panel (dark shades)
gpu_rng = [gpu[g]["rng_ms"] for g in gpu_order]
gpu_md  = [gpu[g]["md_ms"]  for g in gpu_order]
b3 = axL.bar(xg + w/2, gpu_rng, w, color="#fdae61", edgecolor="black", lw=0.4)
b4 = axL.bar(xg + w/2, gpu_md,  w, bottom=gpu_rng, color="#31a354", edgecolor="black", lw=0.4)
for i in range(len(gpu_order)):
    total = gpu_rng[i] + gpu_md[i]
    axL.text(xg[i] + w/2, total * 1.18, f"{total/1000:.2f}s", ha="center", va="bottom", fontsize=7.5)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#fdae61", edgecolor="black", lw=0.4, label="RNG time"),
    Patch(facecolor="#31a354", edgecolor="black", lw=0.4, label="MD time"),
]
axL.legend(handles=legend_elements, loc="lower right",
           frameon=True, facecolor="white", edgecolor="0.7", fontsize=8.5)

axL.set_xticks(x)
axL.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
axL.set_ylabel("time (ms)")
axL.set_title("(a) Absolute time per generator (light = CPU, dark = GPU)")
axL.set_yscale("symlog", linthresh=100)
axL.set_ylim(0, 4.5e4)
axL.grid(axis="y", alpha=0.3, linestyle=":", which="both")

# ---- (b) Fraction of the two timed phases (RNG + MD = 100%) ---------------
frac_cpu_rng = [cpu[g]["rng_ms"] / (cpu[g]["rng_ms"] + cpu[g]["md_ms"]) * 100 for g in order]
frac_cpu_md  = [cpu[g]["md_ms"]  / (cpu[g]["rng_ms"] + cpu[g]["md_ms"]) * 100 for g in order]
frac_gpu_rng = [gpu[g]["rng_ms"] / (gpu[g]["rng_ms"] + gpu[g]["md_ms"]) * 100 for g in gpu_order]
frac_gpu_md  = [gpu[g]["md_ms"]  / (gpu[g]["rng_ms"] + gpu[g]["md_ms"]) * 100 for g in gpu_order]

axR.bar(x - w/2, frac_cpu_rng, w, color="#fee8c8", edgecolor="black", lw=0.4, hatch="..")
axR.bar(x - w/2, frac_cpu_md,  w, bottom=frac_cpu_rng, color="#a1d99b", edgecolor="black", lw=0.4, hatch="..")
axR.bar(xg + w/2, frac_gpu_rng, w, color="#fdae61", edgecolor="black", lw=0.4)
axR.bar(xg + w/2, frac_gpu_md,  w, bottom=frac_gpu_rng, color="#31a354", edgecolor="black", lw=0.4)

for i in range(len(order)):
    # CPU bar - left
    axR.text(x[i] - w/2, max(frac_cpu_rng[i] / 2, 2.8),
             f"{frac_cpu_rng[i]:.1f}%", ha="center", va="center", fontsize=7.2,
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.5))
    axR.text(x[i] - w/2, frac_cpu_rng[i] + frac_cpu_md[i] / 2,
             f"{frac_cpu_md[i]:.1f}%", ha="center", va="center", fontsize=7.5, color="0.1", fontweight="bold",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.65, pad=0.5))
for i in range(len(gpu_order)):
    # GPU bar - right
    axR.text(xg[i] + w/2, frac_gpu_rng[i] / 2,
             f"{frac_gpu_rng[i]:.1f}%", ha="center", va="center", fontsize=7.5)
    axR.text(xg[i] + w/2, frac_gpu_rng[i] + frac_gpu_md[i] / 2,
             f"{frac_gpu_md[i]:.1f}%", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")

axR.set_xticks(x)
axR.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
axR.set_ylabel("share of timed phases (%)")
axR.set_title("(b) Phase share: RNG vs MD (light = CPU, dark = GPU)")
axR.set_ylim(0, 114)
axR.grid(axis="y", alpha=0.3, linestyle=":")
axR.legend(handles=legend_elements, loc="upper right", ncol=2,
           frameon=True, facecolor="white", edgecolor="0.7", fontsize=8.5)

fig.suptitle(
    r"LJ-MD workload breakdown — RNG cost vs MD cost — "
    r"$N=216$, $\gamma=1$, $\Delta t=0.005$, $5 \times 10^{4}$ steps",
    fontsize=11, y=1.04,
)
fig.tight_layout()

for ext in ("pdf", "png"):
    out = os.path.join(FIG, f"rng_md_breakdown.{ext}")
    fig.savefig(out, bbox_inches="tight")
    print(f"  wrote {out}")

print("\nBreakdown:")
print(f"{'gen':<12}{'cpu_rng':>10}{'cpu_md':>10}{'cpu_total':>12}"
      f"{'gpu_rng':>10}{'gpu_md':>10}{'gpu_total':>12}")
for g in order:
    cr, cm = cpu[g]["rng_ms"], cpu[g]["md_ms"]
    if g in gpu:
        gr, gm = gpu[g]["rng_ms"], gpu[g]["md_ms"]
        print(f"{g:<12}{cr:>10.1f}{cm:>10.1f}{cr+cm:>12.1f}{gr:>10.2f}{gm:>10.2f}{gr+gm:>12.2f}")
    else:
        print(f"{g:<12}{cr:>10.1f}{cm:>10.1f}{cr+cm:>12.1f}{'n/a':>10}{'n/a':>10}{'n/a':>12}")