"""Multi-tip inverse-taper BASELINE under the same 180 nm rule: facet stations of n identical full-thickness (220 nm) tips, tip width wt >= 180 nm,
gap g >= 180 nm, SiO2 all round, 1550 nm, full-vector MPB (same settings as bilevel_stations), SMF Gaussian w0 = 5.2 um overlap at best fibre height.
usage: python multitip_stations.py OUTDIR [nworkers]"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["MPLBACKEND"] = "Agg"
import sys, json, time
sys.path.insert(0, "/content/code")
import numpy as np
from multiprocessing import Pool
import esa_mpb as E
H = 0.22; W0 = 5.2
# (name, n_tips, wt, gap) in um
CASES = [("n3_w180_g600", 3, 0.18, 0.60), ("n3_w180_g1000", 3, 0.18, 1.00), ("n3_w180_g1500", 3, 0.18, 1.50), ("n3_w180_g2000", 3, 0.18, 2.00), ("n3_w180_g3000", 3, 0.18, 3.00),
         ("n5_w180_g600", 5, 0.18, 0.60), ("n5_w180_g1000", 5, 0.18, 1.00), ("n5_w180_g1500", 5, 0.18, 1.50), ("n5_w180_g2000", 5, 0.18, 2.00), ("n3_w220_g1000", 3, 0.22, 1.00), ("n3_w220_g1500", 3, 0.22, 1.50),
         ("n1_w180", 1, 0.18, 0.0), ("n2_w180_g180", 2, 0.18, 0.18), ("n3_w180_g180", 3, 0.18, 0.18), ("n5_w180_g180", 5, 0.18, 0.18),
         ("n3_w180_g300", 3, 0.18, 0.30), ("n3_w220_g180", 3, 0.22, 0.18), ("n5_w180_g300", 5, 0.18, 0.30), ("n2_w220_g180", 2, 0.22, 0.18)]

def rects(n, wt, g):
    pitch = wt + g; ys = (np.arange(n) - (n - 1) / 2) * pitch
    return [dict(yc=float(y), zc=0.0, w=wt, t=H, n=E.NSI) for y in ys]

def do(job):
    (name, n, wt, g), pol = job
    fn = f"{OUT}/{name}_{pol}.json"
    if os.path.exists(fn): return
    t0 = time.time(); r = dict(name=name, n=n, wt=wt, gap=g, pol=pol)
    try:
        m = E.solve2d(rects(n, wt, g), pol, cell=(20, 20), res=64, nguess=1.5, zsym=False)
        eta, z0 = E.best_overlap(m, W0, zs=(-0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5))
        r.update(neff=m["neff"], eta=eta, z0=z0, tefrac=E.te_frac(m))
    except Exception as ex:
        r["error"] = repr(ex)[:200]
    r["sec"] = round(time.time() - t0, 1)
    json.dump(r, open(fn, "w")); print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)

if __name__ == "__main__":
    OUT = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    os.makedirs(OUT, exist_ok=True)
    jobs = [(c, pol) for c in CASES for pol in ("TE", "TM")]
    print(len(jobs), "jobs", flush=True)
    with Pool(NW) as p: list(p.imap_unordered(do, jobs))
    print("ALL DONE", flush=True)
