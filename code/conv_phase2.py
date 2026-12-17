"""Convergence of the Phase-2 screening settings (cell 20 um, res 24) against larger cell / finer resolution.
usage: python conv_phase2.py OUTFILE   (Colab, /content/code, meepenv python)"""
import os, sys, json, time
os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, "/content/code")
import numpy as np, esa_mpb as E
H = 0.22; W0 = 5.2; out = sys.argv[1]; R = []
cases = {
    "tip180": ([dict(yc=0, zc=0, w=0.18, t=H, n=E.NSI)], True, (0.0,)),
    "tip140": ([dict(yc=0, zc=0, w=0.14, t=H, n=E.NSI)], True, (0.0,)),
    "strip60x4000": ([dict(yc=0, zc=0, w=4.0, t=0.06, n=E.NSI)], True, (0.0,)),
    "rib90_2000_260": ([dict(yc=0, zc=-0.11 + 0.045, w=2.0, t=0.09, n=E.NSI), dict(yc=0, zc=0.045, w=0.26, t=H - 0.09, n=E.NSI)], False, (-0.3, 0.0, 0.3)),
}
for name, (rects, zs_, zs) in cases.items():
    for pol in ("TE", "TM"):
        for cell, res in ((20, 24), (20, 48), (32, 24), (32, 48)):
            t = time.time()
            try:
                m = E.solve2d(rects, pol, cell=(cell, cell), res=res, nguess=1.46, zsym=zs_)
                v, z0 = E.best_overlap(m, W0, zs=zs)
                d = dict(case=name, pol=pol, cell=cell, res=res, neff=m["neff"], eta=v, sec=round(time.time() - t, 1))
            except Exception as ex:
                d = dict(case=name, pol=pol, cell=cell, res=res, error=repr(ex)[:200])
            R.append(d); print(json.dumps(d), flush=True); json.dump(R, open(out, "w"))
print("ALL DONE", flush=True)
