"""ORANGE re-check: TE overlap of a Si tip (220 nm thick, SiO2 all round) with a 3 um MFD Gaussian (waist 1.5 um), 1550 nm.
Compares full-vector MPB (mpbx.solve) with the semi-vectorial finite-difference solver xs.py used in the ORANGE/JACKFRUIT reports.
One JSON file per tip width in OUT (resumable).  Run from /content/jack with /content/meepenv/bin/python.
usage: python orange_tip.py OUTDIR [w_min w_max w_step] (nm)
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mpbx.py")) else "/content/jack")
import numpy as np, mpbx, xs

NSI, NOX, W0 = 3.476, 1.444, 1.5          # um for W0
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
lo, hi, st = (int(a) for a in sys.argv[2:5]) if len(sys.argv) >= 5 else (100, 300, 10)
for w in range(lo, hi + 1, st):
    fn = f"{out}/tip_{w}.json"
    if os.path.exists(fn):
        continue
    t = time.time()
    row = {"w_nm": w}
    # full vector, MPB: cell 10x10 um, 40 px/um, TE
    neff, F, y, z, frac = mpbx.solve([(0, w * 1e-3, NSI)], "TE", cell=(10, 10), res=40, nox=NOX)
    row.update(mpb_neff=float(neff), mpb_overlap=float(mpbx.overlap(F, y, z, W0)), mpb_TEfrac=float(frac))
    # semi-vectorial FD (xs.py), half domain, 16x16 um window
    g = xs.XS(lam=1.55e-6, Lx=8e-6, Ly=8e-6, pml=2e-6, nsi=NSI, nox=NOX, dfx=10e-9, dfy=10e-9)
    b, E, c = g.guided([(0, w * 1e-9, NSI)], "TE", 1.60, k=4, rcore=3e-6)
    row.update(fd_neff=float(b.real / g.k0), fd_overlap=float(g.overlap(E, W0 * 1e-6)), fd_conc=float(c))
    row["sec"] = round(time.time() - t, 1)
    json.dump(row, open(fn, "w"))
    print(row, flush=True)
