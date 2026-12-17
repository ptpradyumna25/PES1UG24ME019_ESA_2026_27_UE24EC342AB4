"""Fig: total coupler loss vs wavelength for both arms (gel gap), from results/phase4/budget.json (written by budget.py).
Facet overlap recomputed at 1.45/1.50/1.55/1.60/1.65 um (linear interpolation between them), FDTD steps at full resolution, taper
mismatch held at 1550 (assumption stated in the caption)."""
import json, os, numpy as np
from figstyle import plt, C, W1, LS, panel_label
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
b = json.load(open(f"{R}/results/phase4/budget.json"))
fig, axs = plt.subplots(1, 2, figsize=(W1, 2.3), sharey=True)
for ax, pol, lab in zip(axs, ("TE", "TM"), ("(a)", "(b)")):
    for arm, name, col in (("swg", "SWG", C["swg"]), ("bl", "bi-level", C["bl"])):
        k = f"{arm}_{pol}"
        if k not in b or len(b[k]["lam"]) < 3: continue
        L = np.array(b[k]["lam"]) * 1e3; tot = np.array(b[k]["total"])
        ax.plot(L, tot, LS[pol], color=col, label=name)
        pts = np.isin(np.round(L), [1450, 1500, 1550, 1600, 1650])
        ax.plot(L[pts], tot[pts], "o", color=col, ms=3.5, mec="white", mew=0.6)
        ax.plot(L, np.array(b[k]["facet"]), ":", color=col, lw=1.0, label=f"{name}, facet only")
    ax.set_title(pol, loc="left", color=C["ink"]); panel_label(ax, lab); ax.set_xlabel("Wavelength (nm)"); ax.set_xlim(1450, 1650); ax.set_ylim(0, 4)
axs[0].set_ylabel("Coupler loss (dB)"); axs[0].legend(loc="upper right")
fig.savefig(f"{R}/figures/fig_spectra.pdf"); fig.savefig(f"{R}/figures/fig_spectra.png", dpi=200); print("ok")
