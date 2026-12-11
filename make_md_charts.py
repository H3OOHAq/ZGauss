"""
make_md_charts.py — produce a 2-panel PDF/PNG figure from the MD benchmark:

  Panel (a) -- MD wall-time bar chart for the six CPU generators
               (marsaglia, box_muller, zgauss, zgauss8, wallace, ziggurat),
               annotated with the relative factors used in the paper.

  Panel (b) -- radial distribution function g(r) curves overlaid for the
               same six generators. All six must coincide up to sampling
               noise, since g(r) is a strong correctness check: even a
               ~1% mean bias in the noise distribution would shift
               <T> and the g(r) peak height noticeably.

Output: figures/md_bench.pdf and figures/md_bench.png

Plain matplotlib, no scipy dependency.
"""

import os
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIG  = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

with open(os.path.join(DATA, "md_summary.csv"), "r") as f:
    rows = list(csv.DictReader(f))

order     = ["marsaglia", "box_muller", "zgauss", "zgauss8", "wallace", "ziggurat"]
labels    = [r["generator"] for r in rows]
wall_ms   = [float(r["wall_ms"]) for r in rows]
ke        = [float(r["KE"])     for r in rows]
T         = [float(r["T"])      for r in rows]
peak_r    = [float(r["rdf_peak_r"]) for r in rows]
peak_v    = [float(r["rdf_peak_v"]) for r in rows]
speedup   = [float(r["speedup"]) for r in rows]

# reorder to match `order`
def reorder(field):
    m = {r["generator"]: r for r in rows}
    return [m[g][field] for g in order]

wall_ms = [float(x) for x in reorder("wall_ms")]
ke      = [float(x) for x in reorder("KE")]
T       = [float(x) for x in reorder("T")]
peak_r  = [float(x) for x in reorder("rdf_peak_r")]
peak_v  = [float(x) for x in reorder("rdf_peak_v")]
speedup = [float(x) for x in reorder("speedup")]

rdf = {}
for g in order:
    path = os.path.join(DATA, f"rdf_{g}.csv")
    with open(path, "r") as f:
        r = csv.DictReader(f)
        xs, ys = [], []
        for row in r:
            xs.append(float(row["r"]))
            ys.append(float(row["g_r"]))
    rdf[g] = (xs, ys)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.size":        10,
    "axes.labelsize":   11,
    "axes.titlesize":   11,
    "legend.fontsize":  9,
    "figure.dpi":       110,
})

fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.0, 4.0))

# (a) Wall-time bar chart -----------------------------------------------------
display_names = {
    "marsaglia":  "Marsaglia",
    "box_muller": "Box–Muller",
    "zgauss":     "ZGauss",
    "zgauss8":    "ZGauss8",
    "wallace":    "Wallace",
    "ziggurat":   "Ziggurat",
}
colors = {
    "marsaglia":  "#1f77b4",
    "box_muller": "#2ca02c",
    "zgauss":     "#d62728",
    "zgauss8":    "#9467bd",
    "wallace":    "#ff7f0e",
    "ziggurat":   "#8c564b",
}
x_pos = range(len(order))
bars = axL.bar(x_pos, wall_ms,
               color=[colors[g] for g in order],
               edgecolor="black", linewidth=0.6, width=0.62)

for bar, gen, ms, sp in zip(bars, order, wall_ms, speedup):
    axL.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 200,
             f"{ms:.0f} ms\n({sp:.2f}×)",
             ha="center", va="bottom", fontsize=8.5)

axL.set_xticks(list(x_pos))
axL.set_xticklabels([display_names[g] for g in order], rotation=18, ha="right", fontsize=9.5)
axL.set_ylabel("wall-clock time (ms)")
axL.set_title(r"(a) LJ-MD end-to-end runtime, $N=216$, $5 \times 10^{4}$ steps")
axL.set_ylim(0, max(wall_ms) * 1.18)
axL.grid(axis="y", alpha=0.3, linestyle=":")

# (b) g(r) overlay ------------------------------------------------------------
for g in order:
    xs, ys = rdf[g]
    axR.plot(xs, ys, label=display_names[g], color=colors[g], linewidth=1.2)

axR.axvline(x=1.075, color="0.45", linestyle="--", linewidth=0.8, alpha=0.8)
axR.text(1.13, 3.05,
         "1st peak\n$r = 1.075\\,\\sigma$",
         fontsize=8.5, color="0.25", va="top")

axR.set_xlabel(r"$r$ (LJ $\sigma$)")
axR.set_ylabel(r"$g(r)$")
axR.set_title("(b) Radial distribution function g(r), all six generators")
axR.legend(loc="upper right", frameon=True, edgecolor="0.7")
axR.grid(alpha=0.3, linestyle=":")
axR.set_xlim(0.5, 2.5)
axR.set_ylim(0, 3.6)

fig.suptitle(
    "Langevin-thermostat LJ-MD benchmark — "
    r"$N=216$, $\rho \approx 0.857$, $T=1.0$, $\gamma=1.0$, $\Delta t = 0.005$",
    fontsize=11, y=1.01,
)
fig.tight_layout()

for ext in ("pdf", "png"):
    out = os.path.join(FIG, f"md_bench.{ext}")
    fig.savefig(out, bbox_inches="tight")
    print(f"  wrote {out}")

# ---------------------------------------------------------------------------
# Print text summary for the paper
# ---------------------------------------------------------------------------

print("\nMD benchmark summary (for inclusion in the paper):")
print(f"{'generator':<12}{'wall_ms':>10}{'KE':>10}{'PE_proxy_KE_minus_T':>20}"
      f"{'T':>8}{'peak_r':>10}{'peak_g':>10}{'speedup':>10}")
for g, ms, k, t, pr, pv, sp in zip(order, wall_ms, ke, T, peak_r, peak_v, speedup):
    print(f"{g:<12}{ms:>10.1f}{k:>10.3f}{k - 1.5*216*t:>20.3f}"
          f"{t:>8.4f}{pr:>10.4f}{pv:>10.4f}{sp:>10.3f}")