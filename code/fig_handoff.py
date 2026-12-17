"""Fig: single SWG hand-off loss from 3-D FDTD (strip | N SWG periods | strip; T_h = sqrt(T_pair)), TE and TM, for the original W450 hand-off
and the index-matched candidates.  Data: results/phase4/fdtd_spectra.json (exact copy of the Colab runs)."""
import json, os, numpy as np
from figstyle import plt, C, W1, panel_label
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
d = json.load(open(f"{R}/results/phase4/fdtd_spectra.json")); lam = np.array(d["lam"]) * 1e3; runs = d["runs"]
cases = [("W450 → 450 strip", "swg_N6_{p}_r30", C["bl"], ":"), ("W400 → 250 strip", "swg_N8_{p}_r30_W400_s250", C["oth"], "-."),
         ("W350 → 220 strip", "swg_N8_{p}_r30_W350_s220", C["mt"], "--"), ("W300 → 200 strip", "swg_N8_{p}_r30_W300_s200", C["swg"], "-")]
fig, axs = plt.subplots(1, 2, figsize=(W1, 2.2), sharey=True)
for ax, p, lab in zip(axs, ("TE", "TM"), ("(a)", "(b)")):
    for name, key, col, ls in cases:
        k = key.format(p=p)
        if k not in runs: continue
        T = np.array(runs[k]["T"]); k12 = k.replace("N8", "N12")
        if "N8" in k and k12 in runs: T = 0.5 * (T + np.array(runs[k12]["T"]))
        ax.plot(lam, -5 * np.log10(T), ls, color=col, label=name + (", 4×3 µm cell" if name.startswith("W300") else ""))
    kb = f"swg_N8_{p}_r30_W300_s200_big"
    if kb in runs:
        Tb = np.array(runs[kb]["T"]); kb12 = kb.replace("N8", "N12")
        if kb12 in runs: Tb = 0.5 * (Tb + np.array(runs[kb12]["T"]))
        k0 = f"swg_N0_{p}_r30_W300_s200_big"
        if k0 in runs: Tb = Tb / np.array(runs[k0]["T"])
        ax.plot(lam, -5 * np.log10(np.minimum(Tb, 1.0)), "-", color=C["ink"], lw=1.2, label="W300 → 200 strip, 6×5 µm cell (used)")
    ax.set_xlabel("Wavelength (nm)"); ax.set_title(f"{p}", loc="left", color=C["ink"]); panel_label(ax, lab)
    ax.set_xlim(1450, 1650); ax.set_ylim(0, 3.5)
axs[0].set_ylabel("Single hand-off loss (dB)")
axs[1].legend(loc="upper right")
fig.savefig(f"{R}/figures/fig_handoff.pdf"); fig.savefig(f"{R}/figures/fig_handoff.png", dpi=200)
print("ok")
