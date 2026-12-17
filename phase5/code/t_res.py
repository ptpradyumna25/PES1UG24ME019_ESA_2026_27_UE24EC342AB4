"""grid-convergence / validation of the phase-5 FD solver against the phase-1-4 MPB values (unbounded oxide)"""
import sys, json, time, numpy as np; sys.path.insert(0, "/home/user/work/code/phase5")
import fdms as F, geom as G
hf = float(sys.argv[1]); sub = sys.argv[2] == "sub"; names = sys.argv[3].split(","); Y = float(sys.argv[4]) if len(sys.argv) > 4 else 12.5
yn, zn = F.make_grid(Y=Y, ztop=Y - 3.5, sub=sub, hf=hf); g = F.Grid(yn, zn)
C = {"bl_facet": (G.bl(0.15, 0.18, 0), 1.47), "strip450": (G.strip(0.45), 2.4), "thin810": (G.bl(0.15, 0.81, 0), 2.4), "ridge450": (G.bl(0.15, 0.81, 0.45), 2.65),
     "swg_facet_r2": (G.swg(0.22, 180 / 420), 1.47), "swg_facet_r0": (G.swg(0.22, 180 / 420, order=0), 1.47), "thin250": (G.bl(0.15, 0.25, 0), 1.6)}
for nm in names:
    r, ng = C[nm]
    for pol, bc in (("TE", "000A"), ("TM", "000S")):
        t = time.time(); neff, E, H = F.solve(g, r, 2, sub=sub, nguess=ng, bc=bc)
        i = F.fundamental(neff, E, g, pol)
        eta, z0 = F.best_fibre(g, E[i], H[i], pol) if i is not None else (None, None)
        a = abs(2 * (2 * np.pi / 1.55) * neff[i].imag * 1e3 * 10 / np.log(10)) if i is not None else None
        print(json.dumps(dict(case=nm, sub=sub, hf=hf, Y=Y, pol=pol, nodes=[len(yn), len(zn)], neff=round(float(neff[i].real), 5), leak_dB_mm=round(a, 4), eta=round(eta, 4), z0=round(z0, 2), s=round(time.time() - t, 1))), flush=True)
