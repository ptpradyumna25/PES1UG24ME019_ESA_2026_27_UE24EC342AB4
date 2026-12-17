"""Convergence reruns requested by the advisor (Phase 2 settings were res 24 for 2-D, transverse 20 px/um for 3-D Bloch).
 1. ORANGE tip curve, TE/TM, w=120..200 nm, 3 um MFD fibre (w0=1.5 um), full-vector Poynting overlap, cell 16 / res 64 (and cell 24 / res 48 for 140, 150 nm)
 2. weakest-guided case: solid tip 140 nm and 150 nm TE with SMF fibre (w0=5.2 um): cell 20/32/40 at res 48
 3. facet slice of the SWG (Rytov f=0.25 FD-scale equivalent ~ 2-D EMT f=0.35): cell 20/32/40
 4. 3-D Bloch SWG candidates at transverse resolution 20/30/40 px/um
usage: python conv3.py OUTDIR [nworkers]   (resumable, one JSON per task)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["MPLBACKEND"] = "Agg"
import sys, json, time
sys.path.insert(0, "/content/code")
import numpy as np
from multiprocessing import Pool
import esa_mpb as E
OUT = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 8; os.makedirs(OUT, exist_ok=True)
H = 0.22
def swg_rytov(f): return (float(np.sqrt(f * E.NSI ** 2 + (1 - f) * E.NOX ** 2)), float(1 / np.sqrt(f / E.NSI ** 2 + (1 - f) / E.NOX ** 2)))
def do(t):
    fn = f"{OUT}/{t['id']}.json"
    if os.path.exists(fn): return
    t0 = time.time(); r = dict(t)
    try:
        if t["kind"] == "tip":
            m = E.solve2d([dict(yc=0, zc=0, w=t["w"] / 1e3, t=H, n=E.NSI)], t["pol"], cell=(t["cell"], t["cell"]), res=t["res"], nguess=1.46, zsym=True)
            r.update(neff=m["neff"], eta=E.best_overlap(m, t["w0"])[0])
        elif t["kind"] == "emt":
            m = E.solve2d([dict(yc=0, zc=0, w=H, t=H, n=swg_rytov(t["f"]))], t["pol"], cell=(t["cell"], t["cell"]), res=t["res"], nguess=1.44, zsym=True)
            r.update(neff=m["neff"], eta=E.best_overlap(m, 5.2)[0])
        elif t["kind"] == "swg3d":
            Lam, f, W, rt = t["Lam"], t["f"], t["W"], t["rt"]
            m = E.solve3d_bloch(Lam, [dict(xc=0, yc=0, zc=0, lx=f * Lam, w=W, t=H, n=E.NSI)], t["pol"], cell=(20, 20), res=(max(48.0, 24.0 / Lam), rt, rt), nguess=1.46)
            r.update(nB=m["nB"], eta_block=E.best_overlap(m, 5.2, plane=m["E"].shape[0] // 2)[0], eta_mean=E.best_overlap(m, 5.2, plane="mean")[0])
    except Exception as ex:
        r["error"] = repr(ex)[:200]
    r["sec"] = round(time.time() - t0, 1)
    json.dump(r, open(fn, "w")); print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k not in ("kind",)}), flush=True)
def tasks():
    T = []
    for rt, Lam, f, W in ((40, 0.42, 180 / 420, 0.22), (40, 0.36, 0.5, 0.18), (30, 0.42, 180 / 420, 0.22), (30, 0.36, 0.5, 0.18)):
        for pol in ("TE", "TM"):
            T.append(dict(id=f"c3d_L{int(Lam*1e3)}_W{int(W*1e3)}_rt{rt}_{pol}", kind="swg3d", Lam=Lam, f=f, W=W, rt=rt, pol=pol))
    for w in (140, 150):
        for cell in (20, 32, 40):
            T.append(dict(id=f"tip{w}_TE_smf_c{cell}_r48", kind="tip", w=w, pol="TE", cell=cell, res=48, w0=5.2))
    for cell in (20, 32, 40):
        T.append(dict(id=f"emt035_TE_c{cell}_r48", kind="emt", f=0.35, pol="TE", cell=cell, res=48))
    for w in range(120, 201, 10):
        for pol in ("TE", "TM"):
            T.append(dict(id=f"orange_w{w}_{pol}_c16_r64", kind="tip", w=w, pol=pol, cell=16, res=64, w0=1.5))
    return T
if __name__ == "__main__":
    T = tasks(); print(len(T), "tasks", flush=True)
    with Pool(NW) as p: list(p.imap_unordered(do, T))
    print("ALL DONE", flush=True)
