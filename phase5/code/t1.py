"""Task 1: bi-level facet mode with / without the Si substrate under the 3 um BOX; fibre overlap (height optimised, -1..+2 um) and leakage.
usage: t1.py hf sub|nosub Y zsub smax pol"""
import sys, json, time, numpy as np; sys.path.insert(0, "/home/user/work/code/phase5")
import fdms as F, geom as G
hf, sub, Y, zsub, smax, pol = float(sys.argv[1]), sys.argv[2] == "sub", float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
yn, zn = F.make_grid(Y=Y, ztop=Y - 3.5, sub=sub, hf=hf, zsub=zsub); g = F.Grid(yn, zn)
t = time.time(); neff, E, H = F.solve(g, G.bl(0.15, 0.18, 0), 2, sub=sub, nguess=1.46, bc="000A" if pol == "TE" else "000S", absorb=(1.5, 1.5, 0.7 * zsub), smax=smax)
i = F.fundamental(neff, E, g, pol); eta, z0 = F.best_fibre(g, E[i], H[i], pol)
I = np.abs(E[i]) ** 2 * g.dA[..., None]; below = float(I[:, g.zc < -3.11].sum() / I.sum())
print(json.dumps(dict(case="bl_facet", pol=pol, hf=hf, sub=sub, Y=Y, zsub=zsub, smax=smax, neff=round(float(neff[i].real), 6), leak_dB_mm=round(abs(2 * (2 * np.pi / 1.55) * neff[i].imag * 1e4 / np.log(10)), 4),
      eta=round(eta, 4), z0=z0, frac_E2_in_substrate=round(below, 5), s=round(time.time() - t, 1))), flush=True)
