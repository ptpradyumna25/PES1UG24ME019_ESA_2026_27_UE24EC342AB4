"""Common figure style for the report (vector PDF, single-column 17 cm text width).
Palette: validated categorical slots (blue, orange, aqua, violet; validator PASS, contrast WARN -> every series is labelled/legended
and TE/TM also differ by line style).  Arm colours fixed: SWG = blue, bi-level = orange, multi-tip = aqua, other = violet."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = dict(swg="#257de0", bl="#f47230", mt="#00b894", oth="#6a4ce2", ink="#191919", ink2="#666666", grid="#d9d9d9")
LS = dict(TE="-", TM="--")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": C["ink2"], "axes.linewidth": 0.6, "xtick.color": C["ink2"], "ytick.color": C["ink2"], "axes.labelcolor": C["ink"],
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.4, "lines.linewidth": 1.4, "lines.markersize": 4,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})
W1 = 6.7     # full text width, inches (17 cm)
def panel_label(ax, s):
    ax.text(-0.13, 1.02, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", color=C["ink"])
