"""Fig: top-view schematics of the two couplers (not to scale along x; widths to scale within each panel), with the section lengths from
taper_opt (results/phase3/taper_opt_p2_L1.json) and the 180 nm rule annotated.  Pure drawing, no simulated data except the lengths."""
import json, os
import numpy as np
from matplotlib.patches import Rectangle, Polygon
from figstyle import plt, C, W1, panel_label
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
tap = json.load(open(f"{R}/results/phase3/taper_opt_p2_L1.json"))
Lswg, Lstrip = tap["swg"]["both"]["Ltot"], tap["swg_strip"]["both"]["Ltot"]
Lthin, Lridge = tap["bilevel_thin"]["both"]["Ltot"], tap["bilevel_ridge"]["both"]["Ltot"]
SI_FULL, SI_THIN, OX = "#5b6b7a", "#a9b8c6", "#eef2f5"
fig, axs = plt.subplots(2, 1, figsize=(W1, 2.9))
for ax in axs:
    ax.set_aspect("auto"); ax.axis("off"); ax.set_xlim(-0.6, 10.3); ax.set_ylim(-0.85, 0.78)
    ax.add_patch(Rectangle((-0.6, -0.6), 0.25, 1.2, color=OX, lw=0)); ax.text(-0.47, 0.0, "facet", ha="center", va="center", rotation=90, fontsize=6.5, color=C["ink2"])
    ax.plot([-0.35, -0.35], [-0.6, 0.6], color=C["ink2"], lw=0.8)
ys = 0.35   # drawing scale: 1 um of width -> ys units
# (a) SWG arm: x positions in drawing units
ax = axs[0]; panel_label(ax, "(a)")
x = -0.35; per = 0.16
def swg(x0, x1, w0, w1, f0, f1):
    n = int((x1 - x0) / per)
    for i in range(n):
        t = i / max(n - 1, 1); w = w0 + (w1 - w0) * t; f = f0 + (f1 - f0) * t
        ax.add_patch(Rectangle((x0 + i * per, -w * ys * 2 / 2), f * per, w * ys * 2, color=SI_FULL, lw=0))
swg(x, 1.1, 0.22, 0.22, 0.4286, 0.4286)
swg(1.1, 2.6, 0.22, 0.22, 0.4286, 0.5714)
swg(2.6, 5.0, 0.22, 0.30, 0.5714, 0.5714)
ax.add_patch(Polygon([[5.0, -0.20 * ys], [5.0, 0.20 * ys], [8.6, 0.45 * ys], [8.6, -0.45 * ys]], color=SI_FULL, lw=0))
ax.add_patch(Rectangle((8.6, -0.45 * ys), 1.7, 0.90 * ys, color=SI_FULL, lw=0))
lab = dict(fontsize=6.5, ha="center", color=C["ink"])
ax.text(0.3, 0.33, "SWG facet, $W$ 220 nm\nblock 180, gap 240 nm", va="bottom", **lab)
ax.text(2.05, 0.33, "duty cycle\n0.43 → 0.57", va="bottom", **lab)
ax.text(3.8, 0.33, "widen at $f$=0.57\n220 → 300 nm", va="bottom", **lab)
ax.text(5.0, -0.25, "hand-off to 200 nm strip", va="top", **lab)
ax.text(6.8, 0.33, "solid strip taper\n200 → 450 nm", va="bottom", **lab)
ax.text(9.45, 0.33, "450×220 nm\nwire", va="bottom", **lab)
ax.annotate("", xy=(-0.35, -0.66), xytext=(5.0, -0.66), arrowprops=dict(arrowstyle="<->", lw=0.6, color=C["ink2"]))
ax.text(2.3, -0.80, f"SWG section {Lswg:.0f} µm", **lab)
ax.annotate("", xy=(5.0, -0.66), xytext=(8.6, -0.66), arrowprops=dict(arrowstyle="<->", lw=0.6, color=C["ink2"]))
ax.text(6.8, -0.80, f"strip taper {Lstrip:.0f} µm", **lab)
# (b) bi-level arm
ax = axs[1]; panel_label(ax, "(b)")
ax.add_patch(Polygon([[-0.35, -0.18 * ys], [-0.35, 0.18 * ys], [5.4, 0.81 * ys], [5.4, -0.81 * ys]], color=SI_THIN, lw=0))
ax.add_patch(Rectangle((5.4, -0.81 * ys), 3.2, 1.62 * ys, color=SI_THIN, lw=0))
ax.add_patch(Polygon([[5.4, -0.09 * ys], [5.4, 0.09 * ys], [8.6, 0.225 * ys], [8.6, -0.225 * ys]], color=SI_FULL, lw=0))
ax.add_patch(Rectangle((8.6, -0.225 * ys), 1.7, 0.45 * ys, color=SI_FULL, lw=0))
ax.text(0.9, 0.33, "thin level (150 nm)\n$w$ = 180 → 810 nm", va="bottom", **lab)
ax.text(5.4, 0.33, "ridge onset\n(180 nm ridge)", va="bottom", **lab)
ax.text(7.0, -0.33, "ridge 180 → 450 nm on 810 nm slab", va="top", **lab)
ax.text(8.6, 0.33, "slab end\n(overhang 180 nm)", va="bottom", **lab)
ax.text(9.6, -0.15, "450×220 nm\nwire", va="top", **lab)
ax.annotate("", xy=(-0.35, -0.66), xytext=(5.4, -0.66), arrowprops=dict(arrowstyle="<->", lw=0.6, color=C["ink2"]))
ax.text(2.5, -0.80, f"thin-level taper {Lthin:.0f} µm", **lab)
ax.annotate("", xy=(5.4, -0.66), xytext=(8.6, -0.66), arrowprops=dict(arrowstyle="<->", lw=0.6, color=C["ink2"]))
ax.text(7.0, -0.80, f"ridge taper {Lridge:.0f} µm", **lab)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=SI_FULL, label="Si, full 220 nm"), Patch(color=SI_THIN, label="Si, 150 nm level")], loc="lower left",
           bbox_to_anchor=(0.02, -0.06), ncol=2, fontsize=6.5)
fig.text(0.98, -0.03, "Top views; propagation from the fibre (left) to the wire (right). Lengths along the axis not to scale.", ha="right", fontsize=6.5, color=C["ink2"])
fig.subplots_adjust(hspace=0.25)
fig.savefig(f"{R}/figures/fig_geometry.pdf"); fig.savefig(f"{R}/figures/fig_geometry.png", dpi=200)
print("ok")
