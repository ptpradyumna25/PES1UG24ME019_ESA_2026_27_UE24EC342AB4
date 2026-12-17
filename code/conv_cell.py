"""Cell-size check of the facet modes and wavelength scaling of the taper leakage (own code, ESA 2026; MPB, same settings as sens_stations.py).
A (2-D bi-level facet, thin t150 w180): cell 20 / 28 / 36 um at 1.55, and 20 / 36 um at 1.65 um, TE and TM -> neff, eta, leak
B (2-D bi-level mid-taper, thin t150, w 250/350/500 nm): leak at 1.45/1.55/1.65 um (cell 20)
C (3-D SWG): facet (W220, block 180) at cell 28 um, 1.55; station swgA_2 (W220, block 240) at 1.45/1.55/1.65 (cell 20) -> leak scaling
usage: python conv_cell.py OUT NW [A|B|C]"""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, "/content/code")
import numpy as np
from multiprocessing import Pool
import meep as mp
import esa_mpb as E
import sens_stations as S
mp.verbosity(0)

def fam2d(rects, pol, lam, cell):
    par = E._parity(pol, False); tried = []
    for band in (1, 2, 3, 4):
        m = S.solve2d_band(rects, pol, band, lam, par, nguess=1.5, cell=cell)
        te = E.te_frac(m); tried.append((band, round(m["neff"], 5)))
        if (te[0] if pol == "TE" else te[1]) > 0.5: return m, band, te
    return None, None, None

def JOBS():
    J = []
    for pol in ("TE", "TM"):
        for c in (20, 28, 36): J.append((f"A_c{c}_l1.55_{pol}", "A", dict(cell=c, lam=1.55, w=0.18), pol))
        for c in (20, 36): J.append((f"A_c{c}_l1.65_{pol}", "A", dict(cell=c, lam=1.65, w=0.18), pol))
        for w in (0.25, 0.35, 0.50):
            for lam in (1.45, 1.55, 1.65): J.append((f"B_w{int(w*1e3)}_l{lam:.2f}_{pol}", "B", dict(cell=20, lam=lam, w=w), pol))
        J.append((f"C_facet_c28_{pol}", "C", dict(cell=28, lam=1.55, blk=0.18), pol))
        for lam in (1.45, 1.55, 1.65): J.append((f"C_st2_l{lam:.2f}_{pol}", "C", dict(cell=20, lam=lam, blk=0.24), pol))
    return J

def do(job):
    name, kind, p, pol = job; fn = f"{OUT}/{name}.json"
    if os.path.exists(fn): return
    t0 = time.time(); r = dict(name=name, pol=pol, **p)
    try:
        if kind in ("A", "B"):
            m, band, te = fam2d(S.bl_rects(0.15, p["w"], 0), pol, p["lam"], p["cell"])
            if m is None: raise RuntimeError("no mode of the right family")
            r.update(neff=m["neff"], band=band, tefrac=te, leak_dBmm=S.leak(m, pol, m["neff"], p["lam"]))
            if kind == "A": r["eta"], r["z0"] = E.best_overlap(m, S.W0, zs=S.ZS)
        else:
            LAM = 0.42
            m = E.solve3d_bloch(LAM, [dict(xc=0, yc=0, zc=0, lx=p["blk"], w=0.22, t=0.22, n=E.NSI)], pol, lam=p["lam"], cell=(p["cell"], p["cell"]),
                                res=(24.0 / LAM, 30, 30), nguess=1.46)
            ic = m["E"].shape[0] // 2; m["ic"] = ic
            r.update(nB=m["nB"], tefrac=E.te_frac(dict(E=m["E"][ic])), leak_dBmm=S.leak(m, pol, m["nB"], p["lam"]))
            if p["blk"] == 0.18: r["eta"], r["z0"] = E.best_overlap(m, S.W0, zs=S.ZS, plane=ic)
    except Exception as ex:
        r["error"] = repr(ex)[:200]
    r["sec"] = round(time.time() - t0, 1)
    json.dump(r, open(fn, "w")); print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)

if __name__ == "__main__":
    OUT = sys.argv[1]; NW = int(sys.argv[2]); only = sys.argv[3] if len(sys.argv) > 3 else None
    os.makedirs(OUT, exist_ok=True)
    jobs = [j for j in JOBS() if only is None or j[1] == only]
    print(len(jobs), "jobs", flush=True)
    with Pool(NW) as pl: list(pl.imap_unordered(do, jobs))
    print("ALL DONE", flush=True)
