"""3-D Bloch stations of the coarse (all features >= 180 nm) SWG expander + the output strip, full-vector MPB, 1550 nm, SiO2 all round (substrate not included).
Path 'swgA' (period 420 nm; block = f*420, gap = (1-f)*420, both >= 180 nm  =>  f in [0.4286, 0.5714]):
   facet (W=220, f=0.4286)  -> f 0.5 -> f 0.5714 (gap 180 nm)  -> width taper at f=0.5714 : W = 260, 300, 350, 400, 450 nm   -> end: 450 x 220 nm strip (abrupt: the 180 nm gaps close)
Saved per station: nB, eta_block (SMF Gaussian w0=5.2 um, fibre height scanned), the (y,z) field planes at the block centre and at the block end face
(E,H complex64) so that  junctions.py  can take overlaps between stations and with the strip (same 20 um cell, rt px/um grid).
usage: python swg_stations.py OUTDIR [nworkers] [rt=30]"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["MPLBACKEND"] = "Agg"
import sys, json, time
sys.path.insert(0, "/content/code")
import numpy as np
from multiprocessing import Pool
import esa_mpb as E
H = 0.22; LAM = 0.42
STATIONS = [(0.220, 180 / 420), (0.220, 0.5), (0.220, 240 / 420), (0.260, 240 / 420), (0.300, 240 / 420), (0.350, 240 / 420), (0.400, 240 / 420), (0.450, 240 / 420)]

def do(job):
    name, kind, W, f, pol, rt = job
    fn = f"{OUT}/{name}_{pol}.json"
    if os.path.exists(fn): return
    t0 = time.time(); r = dict(name=name, kind=kind, W=W, f=f, pol=pol, rt=rt)
    try:
        if kind == "swg":
            m = E.solve3d_bloch(LAM, [dict(xc=0, yc=0, zc=0, lx=f * LAM, w=W, t=H, n=E.NSI)], pol, cell=(20, 20), res=(24.0 / LAM, rt, rt), nguess=1.46)
            nx = m["E"].shape[0]; ic = nx // 2; ie = int(round(ic + f * LAM / 2 * 24.0 / LAM)) - 1
            eta, z0 = E.best_overlap(m, 5.2, zs=(-0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5), plane=ic)
            r.update(nB=m["nB"], eta_block=eta, z0=z0, ic=ic, ie=ie, nx=nx)
            np.savez_compressed(f"{OUT}/{name}_{pol}.npz", Ec=m["E"][ic].astype(np.complex64), Hc=m["H"][ic].astype(np.complex64), Ee=m["E"][ie].astype(np.complex64), He=m["H"][ie].astype(np.complex64), y=m["y"], z=m["z"])
        else:
            m = E.solve2d([dict(yc=0, zc=0, w=W, t=H, n=E.NSI)], pol, cell=(20, 20), res=rt, nguess=2.0, zsym=True)
            eta, z0 = E.best_overlap(m, 5.2, zs=(0.0,))
            r.update(nB=m["neff"], eta_block=eta, z0=z0)
            np.savez_compressed(f"{OUT}/{name}_{pol}.npz", Ec=m["E"].astype(np.complex64), Hc=m["H"].astype(np.complex64), Ee=m["E"].astype(np.complex64), He=m["H"].astype(np.complex64), y=m["y"], z=m["z"])
    except Exception as ex:
        r["error"] = repr(ex)[:200]
    r["sec"] = round(time.time() - t0, 1)
    json.dump(r, open(fn, "w")); print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)

if __name__ == "__main__":
    OUT = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 4; rt = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    os.makedirs(OUT, exist_ok=True)
    jobs = [("strip450", "strip", 0.45, 0.0, pol, rt) for pol in ("TE", "TM")]
    jobs += [(f"swgA_{i}", "swg", W, f, pol, rt) for i, (W, f) in enumerate(STATIONS) for pol in ("TE", "TM")]
    print(len(jobs), "jobs", flush=True)
    with Pool(NW) as p: list(p.imap_unordered(do, jobs))
    print("ALL DONE", flush=True)
