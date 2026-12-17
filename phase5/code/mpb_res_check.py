"""Resolution check: report's own MPB 2-D facet solve (code/esa_mpb.py settings, 20 um periodic window) at 30/40/64 px/um for the bi-level
facet (thin 180 x 150 nm). Tells whether 30 px/um (the Meep FDTD resolution) resolves these near-cut-off modes."""
import sys, json; sys.path.insert(0, "/home/user/esa_src/ESA_work/code")
import esa_mpb as E, bilevel_stations as B
for res in (30, 40, 64):
    for pol in ("TE", "TM"):
        m = E.solve2d(B.rects(0.15, 0.18, 0.0), pol, cell=(20, 20), res=res, nguess=1.5, zsym=False)
        eta, z0 = E.best_overlap(m, 5.2, zs=(-0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5))
        print("RESULT", json.dumps(dict(res=res, pol=pol, neff=m["neff"], eta=eta)), flush=True)
