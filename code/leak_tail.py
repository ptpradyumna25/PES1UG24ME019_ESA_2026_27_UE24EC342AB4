"""Substrate-leakage ESTIMATE from the full-vector MPB field tail (independent of xs.py): tunnelling of the evanescent tail through the BOX into the Si substrate.
Own derivation (Born-type, 1-D interface, locally exponential tail).  z_s = bottom of the BOX = -(0.11 + t_box) um  (Si mid-height at z = 0, Si 220 nm thick).
Incident tail  A exp(-gamma s), gamma = k0 sqrt(neff^2 - n_ox^2), s = depth below z_s; substrate Si (n_Si = 3.476) with k_zs = k0 sqrt(n_Si^2 - neff^2).
TE (E tangential):  |E_t|^2 = 4 |A|^2 / (1 + (k_zs/gamma)^2);   alpha = (k_zs/k0) (1/neff) int|E_t|^2 dy / int|E|^2 dA
TM (H tangential):  |H_t|^2 = 4 |A|^2 / (1 + q^2), q = (k_zs/gamma)(eps_ox/eps_Si);  alpha = (k_zs/k0) (neff/eps_Si) int|H_t|^2 dy / int|H|^2 dA
(alpha = power attenuation, 1/um; dB/mm = 4.343e3 alpha).  Also returns the fraction of |E|^2 (or |H|^2) below z_s.   Label in the report: ESTIMATED.
usage: python leak_tail.py DIR [tbox_um=3.0] > csv"""
import sys, glob, json, numpy as np
d = sys.argv[1]; tbox = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
NSI, NOX = 3.476, 1.444; lam = 1.55; k0 = 2 * np.pi / lam; zs = -(0.11 + tbox)
print("name,pol,neff,gamma_per_um,alpha_dB_per_mm,frac_below_BOX")
for f in sorted(glob.glob(d + "/*.json")):
    if f.endswith(".bad.json"): continue
    r = json.load(open(f))
    if "error" in r: continue
    pol = r["pol"]; n = r.get("neff", r.get("nB"))
    if n is None or n > 1.7: continue
    z = np.load(f.replace(".json", ".npz")); y, zz = z["y"], z["z"]
    if "E" in z.files: planes = [(z["E"].astype(complex), z["H"].astype(complex))]
    else: planes = [(z["Ec"].astype(complex), z["Hc"].astype(complex)), (z["Ee"].astype(complex), z["He"].astype(complex))]
    dy = y[1] - y[0]; dz = zz[1] - zz[0]; iz = int(np.argmin(abs(zz - zs)))
    g = k0 * np.sqrt(max(n * n - NOX ** 2, 1e-9)); kz = k0 * np.sqrt(NSI ** 2 - n ** 2)
    al = []; fr = []
    for Ef, Hf in planes:
        F = Ef if pol == "TE" else Hf; I = (np.abs(F) ** 2)
        tot = I.sum() * dy * dz; below = I[:, :iz].sum() * dy * dz; line = I[:, iz, 1].sum() * dy      # tangential: y-component of E (TE) or H (TM)
        if pol == "TE": a = (kz / k0) / n * 4 / (1 + (kz / g) ** 2) * line / tot
        else: a = (kz / k0) * n / NSI ** 2 * 4 / (1 + ((kz / g) * (NOX ** 2 / NSI ** 2)) ** 2) * line / tot
        al.append(a); fr.append(below / tot)
    print("%s,%s,%.4f,%.4f,%.4g,%.3g" % (f.split("/")[-1][:-5], pol, n, g, 4.343e3 * np.mean(al), np.mean(fr)))
