"""Solid 220-nm strip taper stations w = 200..450 nm (MPB 2-D, cell 20, res 64, z-symmetric parity => family fixed), consecutive Poynting overlaps,
tail-leakage estimate (3 um BOX, same formula as leak_tail.py), SMF overlap.  usage: python strip_taper.py OUT"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, "/content/code")
import numpy as np
from multiprocessing import Pool
import esa_mpb as E
from sens_stations import leak
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
WS = (0.20, 0.22, 0.25, 0.28, 0.30, 0.35, 0.40, 0.45)
def do(job):
    w, pol = job; fn = f"{OUT}/strip_{int(w*1e3)}_{pol}"
    if os.path.exists(fn + ".json"): return
    m = E.solve2d([dict(yc=0, zc=0, w=w, t=0.22, n=E.NSI)], pol, cell=(20, 20), res=64, nguess=1.6, zsym=True)
    r = dict(w=w, pol=pol, neff=m["neff"], tefrac=E.te_frac(m), leak_dBmm=leak(m, pol, m["neff"], 1.55) if m["neff"] < 1.9 else 0.0)
    np.savez_compressed(fn + ".npz", E=m["E"].astype(np.complex64), H=m["H"].astype(np.complex64)); json.dump(r, open(fn + ".json", "w"))
if __name__ == "__main__":
    with Pool(2) as p: list(p.imap_unordered(do, [(w, pol) for w in WS for pol in ("TE", "TM")]))
    for pol in ("TE", "TM"):
        prev = None
        for w in WS:
            fn = f"{OUT}/strip_{int(w*1e3)}_{pol}"; r = json.load(open(fn + ".json")); z = np.load(fn + ".npz")
            Ec, Hc = z["E"].astype(complex), z["H"].astype(complex); T = None
            if prev is not None: T = E.overlap_poynting(prev[0], prev[1], Ec, Hc)
            print(pol, w, "neff %.4f" % r["neff"], "tefrac", [round(x, 3) for x in r["tefrac"]], "leak %.4g dB/mm" % r["leak_dBmm"], "" if T is None else "T_prev %.5f (%.4f dB)" % (T, -10 * np.log10(T)), flush=True)
            prev = (Ec, Hc)