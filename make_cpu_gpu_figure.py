"""
make_cpu_gpu_figure.py -- CPU vs GPU LJ-MD comparison figure.

Reads:
  data/md_summary.csv       (CPU per-generator wall_ms, KE, T, rdf_peak)
  data/md_gpu_summary.csv   (GPU equivalent)

Produces:
  figures/cpu_gpu_md.pdf and .png  with two panels:
    (a) Wall-time bar chart, side-by-side CPU vs GPU per generator.
    (b) <T> per generator, side-by-side, with horizontal T=1 reference line.

Plain matplotlib, no scipy.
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
            # sem_T is only present in the GPU summary (md_lj_gpu.cu writes a
            # block-averaged standard error; the CPU harness does not).
            sem = row.get("sem_T", "")
            out[row["generator"]] = {
                "wall_ms":     float(row["wall_ms"]),
                "samples_per_s": float(row["samples_per_s"]),
                "KE":          float(row["KE"]) if row["KE"] not in ("nan","inf","-inf") else float("nan"),
                "T":           float(row["T"])  if row["T"]  not in ("nan","inf","-inf") else float("nan"),
                "sem_T":       float(sem) if sem not in ("", "nan") else float("nan"),
                "rdf_peak_r":  float(row["rdf_peak_r"]),
                "rdf_peak_v":  float(row["rdf_peak_v"]),
            }
    return out


cpu = load(os.path.join(DATA, "md_summary.csv"))
gpu = load(os.path.join(DATA, "md_gpu_summary.csv"))

# Stable order
order = ["marsaglia", "box_muller", "zgauss", "zgauss8", "wallace", "ziggurat"]
labels = ["Marsaglia", "Box–Muller", "ZGauss", "ZGauss8", "Wallace", "Ziggurat"]
colors = {
    "marsaglia":  "#1f77b4",
    "box_muller": "#2ca02c",
    "zgauss":     "#d62728",
    "zgauss8":    "#9467bd",
    "wallace":    "#ff7f0e",
    "ziggurat":   "#8c564b",
}
# The ziggurat baseline is CPU-only, so the GPU series covers the subset of
# generators that were also measured on the GPU.
gpu_order = [g for g in order if g in gpu]


plt.rcParams.update({
    "font.size":       10,
    "axes.labelsize":  11,
    "axes.titlesize":  11,
    "legend.fontsize":  9,
    "figure.dpi":      110,
})

fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.0, 4.2))

# (a) Wall-time comparison ---------------------------------------------------
x  = np.arange(len(order))
xg = np.array([order.index(g) for g in gpu_order], dtype=float)
w = 0.4
cpu_wall = [cpu[g]["wall_ms"]   / 1000.0 for g in order]   # s
gpu_wall = [gpu[g]["wall_ms"]   / 1000.0 for g in gpu_order]
b_cpu = axL.bar(x - w/2, cpu_wall, w, color="#9ecae1",
                edgecolor="black", linewidth=0.5, label="CPU (single thread)")
b_gpu = axL.bar(xg + w/2, gpu_wall, w, color=[colors[g] for g in gpu_order],
                edgecolor="black", linewidth=0.5, label="GPU (RTX 4060)")

for i, (b, t) in enumerate(zip(b_cpu, cpu_wall)):
    axL.text(b.get_x() + b.get_width()/2, b.get_height() + 0.2,
             f"{t:.1f}s", ha="center", va="bottom", fontsize=8)
for i, (b, t, g) in enumerate(zip(b_gpu, gpu_wall, gpu_order)):
    speedup = cpu[g]["wall_ms"] / gpu[g]["wall_ms"]
    axL.text(b.get_x() + b.get_width()/2, b.get_height() + 0.2,
             f"{t:.2f}s\n({speedup:.0f}×)",
             ha="center", va="bottom", fontsize=8)

axL.set_xticks(x)
axL.set_xticklabels(labels)
axL.set_ylabel("wall-clock time (s)")
axL.set_title(r"(a) Wall-time per generator, $5\!\times\!10^4$ MD steps")
axL.set_yscale("log")
axL.set_ylim(0.7, 55)
axL.grid(axis="y", alpha=0.3, linestyle=":", which="both")
axL.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="0.7")

# (b) Mean temperature ------------------------------------------------------
# Points, not bars: every value sits within 1% of the target, so bars from
# zero would hide exactly the differences this panel is meant to show.  The
# GPU points carry the block-averaged standard error md_lj_gpu.cu reports.
cpu_T = [cpu[g]["T"] for g in order]
gpu_T = [gpu[g]["T"] for g in gpu_order]
gpu_sem = [gpu[g]["sem_T"] for g in gpu_order]

axR.errorbar(x - w/2, cpu_T, yerr=[0.0] * len(order), fmt="o", ms=6,
             color="#3182bd", ecolor="#3182bd", capsize=3, lw=1.2,
             label="CPU")
# One errorbar call per generator: matplotlib takes a single colour per call,
# so passing the per-generator list fails.
for xi, g, t, s in zip(xg + w/2, gpu_order, gpu_T, gpu_sem):
    axR.errorbar([xi], [t], yerr=[s], fmt="s", ms=6, color=colors[g],
                 ecolor="0.35", capsize=3, lw=1.2,
                 label="GPU (RTX 4060)" if g == gpu_order[0] else None)

for xi, t in zip(x - w/2, cpu_T):
    axR.text(xi, t - 0.0018, f"{t:.4f}", ha="center", va="top", fontsize=7.5)
for xi, t, s in zip(xg + w/2, gpu_T, gpu_sem):
    axR.text(xi, t + s + 0.0008, f"{t:.4f}", ha="center", va="bottom", fontsize=7.5)

axR.axhline(y=1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.7,
            label=r"target $T=1$")
axR.set_xticks(x)
axR.set_xticklabels(labels)
axR.set_ylabel(r"$\langle T \rangle$")
axR.set_title(r"(b) Mean thermostat temperature (GPU: $\pm 1$ block s.e.m.)")
axR.set_ylim(0.984, 1.018)
axR.grid(axis="y", alpha=0.3, linestyle=":")
axR.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="0.7", ncol=3)

fig.suptitle(
    r"LJ-MD end-to-end — CPU vs GPU (RTX 4060) — "
    r"$N=216$, $\rho \approx 0.857$, $\gamma=1$, $\Delta t = 0.005$",
    fontsize=11, y=1.01,
)
fig.tight_layout()

for ext in ("pdf", "png"):
    out = os.path.join(FIG, f"cpu_gpu_md.{ext}")
    fig.savefig(out, bbox_inches="tight")
    print(f"  wrote {out}")

print("\nCPU vs GPU speedups (CPU_wall / GPU_wall):")
for g in order:
    if g not in gpu:
        print(f"  {g:<12}  CPU {cpu[g]['wall_ms']/1000:.2f}s   GPU n/a (CPU-only baseline)")
        continue
    sp = cpu[g]["wall_ms"] / gpu[g]["wall_ms"]
    print(f"  {g:<12}  CPU {cpu[g]['wall_ms']/1000:.2f}s   GPU {gpu[g]['wall_ms']/1000:.2f}s   {sp:.1f}x speedup")