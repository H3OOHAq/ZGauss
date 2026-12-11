"""
make_octagon_geometry.py -- geometric figure of the ZGauss8 octagonal
proposal region, in the same visual style as fig_hexagon_geometry.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
FIG  = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

# ---- Octagon geometry ----
# Regular octagon circumscribed about the unit disk, with a pair of edges
# horizontal.  Tangency at the midpoints of each edge means the inradius
# is 1, so the apothem is 1, and the side length is 2 * tan(pi/8) = sqrt(2) - 1.
#
# Edge half-length (in the (x, y) plane): the apothem is 1, and the half-
# side along the horizontal/vertical edges is tan(pi/8) = sqrt(2) - 1.
#
# Vertices: rotate 8 times around the origin at radius 1/cos(pi/8).
#   R = 1 / cos(pi/8) = sqrt(2) / (sqrt(2 + sqrt(2)))
apothem = 1.0
half_side = np.tan(np.pi / 8)            # = sqrt(2) - 1 ~ 0.4142
R = 1.0 / np.cos(np.pi / 8)              # = 1.0824

# Eight vertices starting from the rightmost, going counter-clockwise.
theta = np.linspace(0, 2 * np.pi, 9)[:-1]  # 0, pi/4, pi/2, ..., 7pi/4
verts = np.column_stack([R * np.cos(theta), R * np.sin(theta)])

# Self-check: an earlier version of this script printed an acceptance rate of
# pi*sqrt(2 - sqrt(2))/4 ~= 0.923 (that expression evaluates to 0.601) and a
# square shrinkage of 7.7%.  Both were wrong.  The octagon's area is
# 8*tan(pi/8) = 3.3137, so the rate is pi/3.3137 = pi(sqrt(2)+1)/8 = 0.9481
# and the area removed from the unit square is 17.16%.
_area_oct = 8.0 * half_side
_accept   = np.pi / _area_oct
_shrink   = 1.0 - _area_oct / 4.0
assert abs(_accept - 0.94806) < 1e-4, f"acceptance rate {_accept}"
assert abs(_shrink - 0.17157) < 1e-4, f"square shrinkage {_shrink}"
print(f"  octagon area = {_area_oct:.4f}, acceptance rate = {_accept:.4f}, "
      f"shrinkage vs square = {100*_shrink:.1f}%")

# Octagon edges (8 of them)
edges = [(verts[i], verts[(i + 1) % 8]) for i in range(8)]

plt.rcParams.update({
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "font.family":      "serif",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

fig, ax = plt.subplots(figsize=(7.2, 6.4))

# 1) Octagon outline + light fill
octagon_patch = Polygon(verts, closed=True,
                        facecolor="#ccebc5", edgecolor="#1b7837",
                        linewidth=1.8, zorder=2, alpha=0.45,
                        label=r"proposal region  $H_{\mathrm{oct}}$")
ax.add_patch(octagon_patch)

# 2) Inscribed unit disk (the acceptance region) -- this is the same as in
# the ZGauss (hex) figure: the acceptance region is unchanged.
disk = Circle((0, 0), 1.0, facecolor="#fbb4ae", edgecolor="#b2182b",
              linewidth=1.6, zorder=3, alpha=0.7,
              label=r"acceptance region  $\{x^2+y^2<1\}$  (unchanged)")
ax.add_patch(disk)

# 3) The 8 triangles (each with apex at origin, base = one octagon edge).
#    These partition the *part of the octagon outside the disk*; ZGauss8
#    generates samples by reflecting neighbouring triangles into each
#    other to form 4 rhombic regions that tile cleanly.
for i in range(8):
    v0, v1 = edges[i]
    tri = Polygon([(0, 0), v0, v1], closed=True,
                  facecolor="none", edgecolor="#1b7837",
                  linewidth=0.9, linestyle=":", zorder=4, alpha=0.7)
    ax.add_patch(tri)

# 4) Mark the 8 vertices
for v in verts:
    ax.plot(v[0], v[1], "o", color="#1b7837", markersize=4.5, zorder=6)

# 5) Show the 4 sampling regions (each pairs two opposite 45-degree triangles):
#    pair w in {0, 1, 2, 3} covers triangles (w, w+4), mapped from the unit square
#    by folding (u0, v0) -> (u0 - 1, v0 - 1) when u0 + v0 > 1.
region_pairs  = [(0, 4), (1, 5), (2, 6), (3, 7)]
region_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
for (i, j), c in zip(region_pairs, region_colors):
    for idx in (i, j):
        v0, v1 = edges[idx]
        tri_patch = Polygon([(0, 0), v0, v1], closed=True,
                            facecolor=c, edgecolor=c, linewidth=1.1,
                            alpha=0.30, zorder=2.6)
        ax.add_patch(tri_patch)

# 6) Annotate key regions -- positioned well inside the axes so nothing clips.
ax.annotate("acceptance region\n(unit disk)\nunchanged from\nMarsaglia / ZGauss",
            xy=(-0.45, 0.15), xytext=(-1.42, 0.35),
            ha="center", va="center", fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.0),
            color="#7a0d18", zorder=8)
ax.annotate("proposal region:\nregular octagon $H_{\\mathrm{oct}}$\n(shrinks square by $17.2\\%$)",
            xy=(0.78, 0.78), xytext=(1.32, 1.45),
            ha="center", va="center", fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.0),
            color="#0e4d24", zorder=8)
ax.annotate("4 sampling regions:\neach pairs two opposite\n$45^\\circ$ triangular wedges",
            xy=(-0.55, 0.75), xytext=(-1.30, 1.45),
            ha="center", va="center", fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0),
            color="#0a3d6b", zorder=8)

# 7) Title + axis cosmetics
ax.set_xlim(-1.95, 1.95)
ax.set_ylim(-1.85, 1.85)
ax.set_aspect("equal")
ax.axhline(0, color="0.5", lw=0.4, zorder=0)
ax.axvline(0, color="0.5", lw=0.4, zorder=0)
ax.grid(alpha=0.25, linestyle=":", lw=0.4)
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$")
ax.set_title(r"ZGauss8 — octagonal proposal region (acceptance rate $\pi(\sqrt{2}+1)/8 \approx 0.948$)")

# 8) Legend -- 4 sampling regions (one entry per opposite-triangle pair)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
legend_handles = [
    Patch(facecolor="#fbb4ae", edgecolor="#b2182b", alpha=0.7,
          label=r"acceptance region  $\{x^2+y^2<1\}$"),
    Patch(facecolor="#ccebc5", edgecolor="#1b7837", alpha=0.45,
          label=r"proposal region  $H_{\mathrm{oct}}$ (octagon)"),
]
for w_idx, ((i, j), c) in enumerate(zip(region_pairs, region_colors)):
    legend_handles.append(Patch(facecolor=c, edgecolor=c, alpha=0.35,
                                 label=fr"region $w={w_idx}$ (opposite wedges)"))
legend_handles.append(Line2D([0], [0], color="#1b7837", lw=0.9, ls=":",
                              label="8 triangular sub-wedges"))
ax.legend(handles=legend_handles, loc="lower left", frameon=True,
          facecolor="white", edgecolor="0.7", fontsize=8.0, ncol=1)

fig.tight_layout()
for ext in ("pdf", "png"):
    out = os.path.join(FIG, f"octagon_geometry.{ext}")
    fig.savefig(out, bbox_inches="tight")
    print(f"  wrote {out}")
