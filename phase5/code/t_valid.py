import sys, time, json, numpy as np
sys.path.insert(0, "/home/user/work/code/phase5")
import fdms as F, geom as G
sub = sys.argv[1] == "sub"; Y = float(sys.argv[2]); nm = int(sys.argv[3]) if len(sys.argv) > 3 else 6
HF = float(sys.argv[5]) if len(sys.argv) > 5 else 0.01
yn, zn = F.make_grid(Y=Y, ztop=Y - 3.5, sub=sub, hf=HF)
g = F.Grid(yn, zn); print("grid", len(yn), len(zn), flush=True)
cases = {"bl_facet": G.bl(0.15, 0.18, 0), "swg_facet_r2": G.swg(0.22, 180 / 420), "strip450": G.strip(0.45), "thin810": G.bl(0.15, 0.81, 0)}
for name in sys.argv[4].split(","):
    t = time.time(); r = cases[name]
    ng = 1.47 if "facet" in name else 2.6
    neff, E, H = F.solve(g, r, nm, sub=sub, nguess=ng)
    for pol in ("TE", "TM"):
        i = F.fundamental(neff, E, g, pol)
        if i is None: print(name, pol, "none", np.round(neff, 4)); continue
        eta, z0 = F.best_fibre(g, E[i], H[i], pol)
        a = 2 * (2 * np.pi / 1.55) * neff[i].imag * 1e3 * 10 / np.log(10)
        print(json.dumps(dict(case=name, sub=sub, Y=Y, pol=pol, neff=round(neff[i].real, 5), loss_dB_mm=round(float(abs(a)), 4), eta=round(eta, 4), z0=z0, s=round(time.time() - t, 1))), flush=True)
