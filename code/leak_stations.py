"""Substrate-leakage ESTIMATE for the stations (label in the report: 'estimated').
Method: the JOB cross-section solver (xs.py, semi-vectorial FD with absorbing walls, 3 um BOX on Si substrate, 8 um top oxide) via xs2.XS2 supports rectangles
with their own thickness / vertical position. Its absolute n_eff is wrong for confined modes (semi-vectorial), so the Si index n_c of the rectangles is CALIBRATED
per station until the all-oxide n_eff (xs, no substrate) equals the full-vector MPB n_eff of that station; the leakage is then read from Im(beta) of the same
structure on the real stack. The calibration removes the n_eff error, not the field-shape error -> label 'estimated', not 'computed'.
usage: python leak_stations.py OUTJSON  [bilevel_dir swg_dir]"""
import os, sys, json, glob, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, "/content/jack"); sys.path.insert(0, "/content/code")
import numpy as np
from scipy.optimize import brentq
from multiprocessing import Pool
import xs, xs2
h = xs.h

def rects_for(job, nc):
    kind = job["kind"]
    if kind == "bl":                         # bi-level: thin strip (width wl, thickness tL, bottom aligned) [+ ridge width wr on top]
        tL, wl, wr = job["tL"] * 1e-6, job["wl"] * 1e-6, job["wr"] * 1e-6
        r = [(0, wl, nc, None, tL, -h / 2 + tL / 2)]
        if wr > 0 and tL < h - 1e-9: r.append((0, wr, nc, None, h - tL, -h / 2 + tL + (h - tL) / 2))
        return r
    return [(0, job["W"] * 1e-6, nc, None, h, 0.0)]    # swg (EMT core) / strip: full thickness, width W

def neff_ox(job, nc, pol):
    g = xs2.XS2(lam=1.55e-6, Lx=22e-6, Ly=14e-6, kappa=0.15, pml=3e-6, dfx=10e-9, dfy=10e-9, dmax=200e-9)   # oxide everywhere (tbox None)
    b, E, c = g.guided(rects_for(job, nc), pol, max(1.50, job["neff"] + 0.03), k=16, rcore=3e-6)
    return float(b.real / g.k0)

def do(job):
    t0 = time.time(); pol = job["pol"]; out = dict(job)
    try:
        f = lambda nc: neff_ox(job, nc, pol) - job["neff"]
        lo, hi = 2.0, 5.0
        flo, fhi = f(lo), f(hi)
        if flo * fhi > 0: raise ValueError(f"no bracket {flo:.4f} {fhi:.4f}")
        nc = brentq(f, lo, hi, xtol=2e-4, maxiter=40)
        g = xs2.XS2(lam=1.55e-6, Lx=30e-6, tbox=3e-6, ttop=8e-6, kappa=0.15, kappa_sub=3.0, pml=4e-6, xf=0.4e-6, dmax=200e-9, dmaxy=45e-9, tsub=6e-6, tair=5e-6)
        b, E, c = g.guided(rects_for(job, nc), pol, job["neff"] - 0.0002, k=12, rcore=3e-6)
        out.update(nc=float(nc), neff_fd_sub=float(b.real / g.k0), leak_dB_mm=float(xs.leak_db_per_um(b) * 1e3), conc=float(c))
    except Exception as ex:
        out["error"] = repr(ex)[:200]
    out["sec"] = round(time.time() - t0, 1); print(json.dumps(out), flush=True); return out

def collect(bdir, sdir):
    J = []
    for f in sorted(glob.glob(f"{bdir}/*.json")):
        if f.endswith(".bad.json"): continue
        r = json.load(open(f))
        if "error" in r or "neff" not in r or r["neff"] > 1.62: continue   # strongly guided stations: leakage negligible, not estimated
        J.append(dict(kind="bl", name=f"{r['path']}_{r['i']:02d}", tL=r["tL"], wl=r["wl"], wr=r["wr"], pol=r["pol"], neff=r["neff"]))
    for f in sorted(glob.glob(f"{sdir}/*.json")):
        if f.endswith(".bad.json"): continue
        r = json.load(open(f))
        if "error" in r or "nB" not in r or r["nB"] > 1.62: continue
        J.append(dict(kind="swg" if r["kind"] == "swg" else "strip", name=r["name"], W=r["W"], f=r["f"], pol=r["pol"], neff=r["nB"]))
    return J

if __name__ == "__main__":
    outj = sys.argv[1]; bdir = sys.argv[2] if len(sys.argv) > 2 else "/content/out/bilevel"; sdir = sys.argv[3] if len(sys.argv) > 3 else "/content/out/swg"
    nw = int(os.environ.get("NW", "3"))
    J = collect(bdir, sdir); print(len(J), "stations", flush=True)
    with Pool(nw) as p: R = p.map(do, J, chunksize=1)
    json.dump(R, open(outj, "w"))
