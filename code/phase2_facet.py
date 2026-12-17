"""Phase 2 facet screening (full-vector MPB, own overlap; SMF Gaussian w0 = 5.2 um; SiO2 all round, no substrate yet).
 A  solid full-thickness tips                 (baseline: why a single >=180 nm tip cannot work for SMF)
 B  thin strips / rib (bi-level) cross-sections
 C  SWG 3D Bloch modes, candidates obeying block>=180, gap>=180   (+ 2D Rytov effective-medium comparison)
One JSON per task in OUT (resumable). usage: python phase2_facet.py OUT [nworkers] [groups e.g. ABC]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["MPLBACKEND"] = "Agg"
import sys, json, time, math
sys.path.insert(0, "/content/code")
import numpy as np
from multiprocessing import Pool
import esa_mpb as E

OUT = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 8; GROUPS = sys.argv[3] if len(sys.argv) > 3 else "ABC"
os.makedirs(OUT, exist_ok=True)
W0 = 5.2; H = 0.22

def swg_rytov(f, nsi=E.NSI, nox=E.NOX):
    return (float(np.sqrt(f * nsi ** 2 + (1 - f) * nox ** 2)), float(1 / np.sqrt(f / nsi ** 2 + (1 - f) / nox ** 2)))

def do(task):
    fn = f"{OUT}/{task['id']}.json"
    if os.path.exists(fn): return task["id"], "skip"
    t = time.time(); r = dict(task)
    try:
        k = task["kind"]
        if k == "tip2d":
            m = E.solve2d(task["rects"], task["pol"], cell=(20, 20), res=24, nguess=task.get("nguess", 1.46), zsym=task["zsym"])
            v, z0 = E.best_overlap(m, W0, zs=task.get("zs", (0.0,)))
            r.update(neff=m["neff"], eta=v, z0=z0, tefrac=E.te_frac(m))
        elif k == "emt2d":
            m = E.solve2d([dict(yc=0, zc=0, w=task["W"], t=H, n=swg_rytov(task["f"]))], task["pol"], cell=(20, 20), res=24, nguess=1.46)
            v, z0 = E.best_overlap(m, W0)
            r.update(neff=m["neff"], eta=v, tefrac=E.te_frac(m))
        elif k == "swg3d":
            Lam, f, W = task["Lam"], task["f"], task["W"]
            res = (max(48.0, 24.0 / Lam), 20, 20)
            m = E.solve3d_bloch(Lam, [dict(xc=0, yc=0, zc=0, lx=f * Lam, w=W, t=H, n=E.NSI)], task["pol"], cell=(20, 20), res=res, nguess=1.46)
            nx = m["E"].shape[0]
            eb = E.best_overlap(m, W0, plane=nx // 2)[0]; eg = E.best_overlap(m, W0, plane=0)[0]; em = E.best_overlap(m, W0, plane="mean")[0]
            r.update(nB=m["nB"], eta_block_plane=eb, eta_gap_plane=eg, eta_mean_field=em, lambda_bragg_nm=2 * m["nB"] * Lam * 1e3, nx=int(nx),
                     tefrac=E.te_frac(m), block_nm=f * Lam * 1e3, gap_nm=(1 - f) * Lam * 1e3)
        r["sec"] = round(time.time() - t, 1)
    except Exception as e:
        r["error"] = repr(e); r["sec"] = round(time.time() - t, 1)
    json.dump(r, open(fn, "w")); print(r.get("id"), {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ("neff", "eta", "nB", "eta_block_plane", "eta_gap_plane", "error", "sec")}, flush=True)
    return task["id"], "ok"

def tasks():
    T = []
    if "A" in GROUPS:                                   # solid tips, full 220 nm thickness
        for w in (120, 140, 160, 180, 200, 220, 260, 300, 400):
            for pol in ("TE", "TM"):
                T.append(dict(id=f"A_w{w}_{pol}", kind="tip2d", grp="A", w_nm=w, t_nm=220, pol=pol, zsym=True, rects=[dict(yc=0, zc=0, w=w / 1e3, t=H, n=E.NSI)]))
    if "B" in GROUPS:                                   # thin strips (single level) and ribs (two levels)
        for ts in (40, 50, 60, 70, 80, 90, 100, 110, 130, 150):
            for ws in (180, 220, 300, 400, 600, 1000, 2000, 4000):
                for pol in ("TE", "TM"):
                    T.append(dict(id=f"B_t{ts}_w{ws}_{pol}", kind="tip2d", grp="B", t_nm=ts, w_nm=ws, pol=pol, zsym=True, rects=[dict(yc=0, zc=0, w=ws / 1e3, t=ts / 1e3, n=E.NSI)]))
        for ts in (60, 90, 110, 130, 150):               # rib: slab ts wide ws + ridge (220-ts) of width wr on top, asymmetric in z
            for ws in (1000, 2000, 4000):
                for wr in (180, 260, 400):
                    for pol in ("TE", "TM"):
                        hr = H - ts / 1e3
                        # geometry (z up, total stack = 220 nm centred at z=0): slab occupies z in [-110, -110+ts] nm; ridge z in [-110+ts, 110] nm
                        rects = [dict(yc=0, zc=-0.11 + ts / 2e3, w=ws / 1e3, t=ts / 1e3, n=E.NSI), dict(yc=0, zc=ts / 2e3, w=wr / 1e3, t=hr, n=E.NSI)]
                        T.append(dict(id=f"B_rib_t{ts}_ws{ws}_wr{wr}_{pol}", kind="tip2d", grp="B", t_nm=ts, ws_nm=ws, wr_nm=wr, pol=pol, zsym=False, zs=(-0.3, 0.0, 0.3), rects=rects))
    if "C" in GROUPS:                                   # SWG 3D Bloch candidates (block, gap >= 180 nm) + Rytov 2D comparison
        cands = [(480, 0.375, 220), (360, 0.5, 180), (360, 0.5, 220), (420, 180 / 420, 220), (400, 180 / 400, 200), (540, 180 / 540, 220), (500, 180 / 500, 220), (360, 0.5, 260)]
        for Lam, f, W in cands:
            for pol in ("TE", "TM"):
                T.append(dict(id=f"C_L{Lam}_f{f:.3f}_W{W}_{pol}", kind="swg3d", grp="C", Lam=Lam / 1e3, f=f, W=W / 1e3, pol=pol))
                T.append(dict(id=f"C_emt_f{f:.3f}_W{W}_{pol}", kind="emt2d", grp="C", f=f, W=W / 1e3, pol=pol))
    return T

if __name__ == "__main__":
    T = tasks(); print(len(T), "tasks", flush=True)
    T.sort(key=lambda t: 0 if t["grp"] == "C" and t["kind"] == "swg3d" else 1)   # slow 3D jobs first for load balance
    with Pool(NW) as p:
        for _ in p.imap_unordered(do, T, chunksize=1): pass
    print("ALL DONE", flush=True)
