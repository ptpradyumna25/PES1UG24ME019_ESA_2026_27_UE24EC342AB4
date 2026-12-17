"""Full-vector (MPB) stations of candidate bi-level (two-etch-level) tapers on 220 nm SOI, SiO2 all round, 1550 nm (substrate NOT included here).
Level L (thin): thickness tL, strip width wl (full 220 nm - tL ridge, width wr, sits on top, centred).  z = 0 at the Si mid-height, Si occupies z in [-110, +110] nm.
 thin strip: z in [-110, -110 + tL];  ridge: z in [-110 + tL, +110].
Station list is given by `PATHS`; per station we store neff, SMF-Gaussian overlap eta (best fibre height), mode fractions, and the fields (npz) so that
consecutive-station overlaps (abrupt-junction / mismatch losses) can be computed afterwards.
usage: python bilevel_stations.py OUTDIR [nworkers] [pathname...]    (resumable; one npz + json per station)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["MPLBACKEND"] = "Agg"
import sys, json, time
sys.path.insert(0, "/content/code")
import numpy as np
from multiprocessing import Pool
import esa_mpb as E
H = 0.22; W0 = 5.2

def rects(tL, wl, wr):
    r = [dict(yc=0, zc=-0.11 + tL / 2, w=wl, t=tL, n=E.NSI)]
    if wr and wr > 0 and tL < H - 1e-9:
        hr = H - tL; r.append(dict(yc=0, zc=-0.11 + tL + hr / 2, w=wr, t=hr, n=E.NSI))
    return r

def PATHS():
    """Rule: every drawn dimension (strip/ridge widths, slab margin beside a ridge, gaps) >= 180 nm.
    A ridge of width wr needs a slab at least wr + 360 nm wide, so the ridge (180 -> 450 nm) lives on an 810 nm wide thin level.
    Stations are fundamental modes only; continuous sections get a mismatch rate from consecutive overlaps,
    the two real abrupt steps are (a) ridge onset (thin strip 810 -> same strip + 180 nm ridge) and (b) slab end (450 ridge on 810 slab -> 450 x 220 strip)."""
    P = {}
    tw = (180, 200, 220, 250, 300, 350, 400, 450, 540, 650, 810)
    P["thin_t150"] = [(0.15, w / 1e3, 0.0) for w in tw]
    P["ridge_t150_ws810"] = [(0.15, 0.81, wr / 1e3) for wr in (180, 220, 260, 300, 350, 400, 450)] + [(0.22, 0.45, 0.0)]
    P["thin_t130"] = [(0.13, w / 1e3, 0.0) for w in (180, 200, 220, 250, 300, 350, 400)]
    return P

def do(job):
    name, i, (tL, wl, wr), pol = job
    fn = f"{OUT}/{name}_{i:02d}_{pol}.json"
    if os.path.exists(fn): return
    t0 = time.time(); r = dict(path=name, i=i, tL=tL, wl=wl, wr=wr, pol=pol)
    try:
        weak = (wr == 0 and wl < 0.35) or (wr > 0 and wr < 0.26 and False)
        cell, res = (20, 64)
        m = E.solve2d(rects(tL, wl, wr), pol, cell=(cell, cell), res=res, nguess=1.5, zsym=False)
        zs = (-0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5)
        eta, z0 = E.best_overlap(m, W0, zs=zs)
        r.update(neff=m["neff"], eta=eta, z0=z0, tefrac=E.te_frac(m), cell=cell, res=res)
        np.savez_compressed(f"{OUT}/{name}_{i:02d}_{pol}.npz", E=m["E"].astype(np.complex64), H=m["H"].astype(np.complex64), y=m["y"], z=m["z"])
    except Exception as ex:
        r["error"] = repr(ex)[:200]
    r["sec"] = round(time.time() - t0, 1)
    json.dump(r, open(fn, "w")); print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)

if __name__ == "__main__":
    OUT = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 8; names = sys.argv[3:]
    os.makedirs(OUT, exist_ok=True)
    jobs = [(n, i, s, pol) for n, st in PATHS().items() if (not names or n in names) for i, s in enumerate(st) for pol in ("TE", "TM")]
    print(len(jobs), "jobs", flush=True)
    with Pool(NW) as p: list(p.imap_unordered(do, jobs))
    print("ALL DONE", flush=True)
