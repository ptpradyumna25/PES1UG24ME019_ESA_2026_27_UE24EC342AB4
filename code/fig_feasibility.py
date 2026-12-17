"""Feasibility map of an SWG under a minimum feature size: period vs duty cycle.  Analytic (no simulation).
Rules: block = f*L >= Fmin, gap = (1-f)*L >= Fmin; sub-wavelength (no first-order Bragg reflection) lam_min > 2 n_B L  =>  L < lam_min / (2 n_B).
Output: ../figures/fig_feasibility.pdf  (+ .png preview) and ../results/feasibility_map.csv (corner points)."""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "figures"); RES = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True); os.makedirs(RES, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
FMIN, LAMMIN = 180.0, 1500.0
L = np.linspace(200, 620, 600)
fig, ax = plt.subplots(figsize=(3.45, 2.7))
lo, hi = FMIN / L, 1 - FMIN / L
ax.fill_between(L, 0.1, np.minimum(lo, 0.9), color="0.75", lw=0)             # block < 180 nm
ax.fill_between(L, np.maximum(hi, 0.1), 0.9, color="0.75", lw=0)             # gap < 180 nm
ok = hi > lo
ax.fill_between(L[ok], lo[ok], hi[ok], color="#cfe3f5", lw=0)                # legal region
ax.plot(L, lo, "k-", lw=0.6); ax.plot(L, hi, "k-", lw=0.6)
for nb, c in ((1.45, "#1b7837"), (1.8, "#b35806"), (2.15, "#c51b7d")):
    Lb = LAMMIN / (2 * nb); ax.axvline(Lb, color=c, ls="--", lw=0.9)
    ax.text(Lb - 4, 0.855, f"$n_B$={nb:g}", rotation=90, ha="right", va="top", color=c, fontsize=7)
ax.plot(250, 0.375, "o", mfc="w", mec="k", ms=4); ax.annotate("JOB-Jackfruit\n(250 nm, 0.38)", (250, 0.375), (212, 0.17), fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.5))
ax.plot(360, 0.5, "s", color="k", ms=3.5); ax.text(364, 0.515, "min. period", fontsize=6.5)
ax.text(560, 0.17, "block $<$ 180 nm", fontsize=6.5, ha="center"); ax.text(560, 0.83, "gap $<$ 180 nm", fontsize=6.5, ha="center")
ax.text(520, 0.5, "legal", fontsize=7, ha="center", color="#1f4e79")
ax.set_xlim(200, 620); ax.set_ylim(0.1, 0.9)
ax.set_xlabel("Period $\\Lambda$ (nm)"); ax.set_ylabel("Duty cycle $f$ (Si fraction)")
ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, "fig_feasibility.pdf")); fig.savefig(os.path.join(OUT, "fig_feasibility.png"), dpi=200)
with open(os.path.join(RES, "feasibility_map.csv"), "w") as fh:
    fh.write("quantity,value\n")
    fh.write(f"min_period_nm,{2*FMIN:.0f}\nduty_at_min_period,0.5\n")
    for nb in (1.444, 1.45, 1.6, 1.8, 2.15, 2.4):
        fh.write(f"bragg_period_limit_nm_at_n_B_{nb},{LAMMIN/(2*nb):.1f}\n")
    fh.write(f"jackfruit_block_nm_at_f0.35,{0.35*250:.1f}\njackfruit_gap_nm_at_f0.35,{0.65*250:.1f}\njackfruit_block_nm_at_f0.40,{0.40*250:.1f}\njackfruit_gap_nm_at_f0.40,{0.60*250:.1f}\n")
print("done")
