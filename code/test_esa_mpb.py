"""Validation of esa_mpb.py: (1) 450x220 wire n_eff vs resolution, (2) Poynting vs single-component overlap for ORANGE-type tips,
(3) z-symmetry flag consistency.  run: MPLBACKEND=Agg python test_esa_mpb.py"""
import sys, time
sys.path.insert(0, "/content/code")
import numpy as np, esa_mpb as E, mpbx

print("1) 450x220 nm wire in SiO2, lam=1.55 um, TE and TM")
for res in (32, 48, 64):
    for pol in ("TE", "TM"):
        t = time.time()
        m = E.solve2d([dict(yc=0, zc=0, w=0.45, t=0.22, n=E.NSI)], pol, cell=(4, 4), res=res, nguess=2.3)
        print(f"  res {res} {pol}: neff={m['neff']:.5f}  ({time.time()-t:.1f}s)", flush=True)

print("2) tip 220 nm thick, 3 um MFD (w0=1.5 um): mpbx single-component vs Poynting overlap")
for w in (140, 180, 220):
    for pol in ("TE", "TM"):
        m = E.solve2d([dict(yc=0, zc=0, w=w * 1e-3, t=0.22, n=E.NSI)], pol, cell=(10, 10), res=40)
        v, z0 = E.best_overlap(m, 1.5)
        old = None
        if pol == "TE":
            neff, F, y, z, fr = mpbx.solve([(0, w * 1e-3, 3.476)], "TE", cell=(10, 10), res=40)
            old = mpbx.overlap(F, y, z, 1.5)
        print(f"  w={w} {pol}: neff={m['neff']:.5f} eta_Poynting={v:.4f}  eta_single_component={old}  TE-frac,TM-frac={E.te_frac(m)}", flush=True)

print("3) z-symmetry flag consistency (wire 450x220, TE)")
a = E.solve2d([dict(yc=0, zc=0, w=0.45, t=0.22, n=E.NSI)], "TE", cell=(4, 4), res=32, nguess=2.3, zsym=True)
b = E.solve2d([dict(yc=0, zc=0, w=0.45, t=0.22, n=E.NSI)], "TE", cell=(4, 4), res=32, nguess=2.3, zsym=False)
print(f"  neff zsym={a['neff']:.5f}  no-zsym={b['neff']:.5f}")
