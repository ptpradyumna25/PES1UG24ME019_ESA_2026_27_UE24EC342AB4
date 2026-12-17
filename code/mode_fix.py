"""Re-solve bi-level stations whose fundamental-mode search returned the WRONG polarisation family (TM request, TE-dominant field).
Scans the MPB search guess (nguess) and keeps the highest-n_eff mode with the requested polarisation fraction > 0.5; old result saved as *.bad.json.
usage: python mode_fix.py OUTDIR [nworkers]"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["MPLBACKEND"] = "Agg"
import sys, json, glob, time
sys.path.insert(0, "/content/code")
import numpy as np
from multiprocessing import Pool
import esa_mpb as E
import bilevel_stations as B
W0 = 5.2
GUESS = {"TM": (1.56, 1.64, 1.72, 1.80, 1.50, 1.88), "TE": (2.0, 1.8, 2.3, 1.6)}

import meep as mp
from meep import mpb

def solve_band(rects, pol, band, nguess, cell=20, res=64, lam=1.55):
    """like esa_mpb.solve2d but returns band number `band` (1 = highest n in the symmetry class) via find_k(band..band)."""
    ms = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0, cell, cell)), geometry=E._geom(rects), default_material=mp.Medium(index=E.NOX),
                        resolution=res, num_bands=band)
    k = ms.find_k(E._parity(pol, False), 1 / lam, band, band, mp.Vector3(1), 1e-6, nguess / lam, E.NOX / lam * 0.98, E.NSI / lam)
    Ef = np.squeeze(ms.get_efield(band, bloch_phase=False)); Hf = np.squeeze(ms.get_hfield(band, bloch_phase=False))
    ny, nz = Ef.shape[:2]
    y = (np.arange(ny) + 0.5) / ny * cell - cell / 2; z = (np.arange(nz) + 0.5) / nz * cell - cell / 2
    return dict(neff=float(k[0] * lam), E=Ef, H=Hf, y=y, z=z, pol=pol)

def fix(fn):
    r = json.load(open(fn)); pol = r["pol"]; P = B.PATHS()[r["path"]]; tL, wl, wr = P[r["i"]]
    t0 = time.time(); tried = []; best = None
    for band in (2, 3, 4):
        try:
            m = solve_band(B.rects(tL, wl, wr), pol, band, 1.7)
        except Exception as ex:
            tried.append((band, repr(ex)[:60])); continue
        te = E.te_frac(m); frac = te[1] if pol == "TM" else te[0]
        tried.append((band, round(m["neff"], 4), [round(x, 2) for x in te]))
        if frac > 0.5: best = (m, band, te); break
    if best is not None:
        m, band, te = best
        eta, z0 = E.best_overlap(m, W0, zs=(-0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5))
        if not os.path.exists(fn.replace(".json", ".bad.json")): os.replace(fn, fn.replace(".json", ".bad.json"))
        r2 = dict(r); r2.update(neff=m["neff"], eta=eta, z0=z0, tefrac=te, cell=20, res=64, band=band, scanned=tried, sec=round(time.time() - t0, 1))
        np.savez_compressed(fn.replace(".json", ".npz"), E=m["E"].astype(np.complex64), H=m["H"].astype(np.complex64), y=m["y"], z=m["z"])
        json.dump(r2, open(fn, "w")); print("FIXED", os.path.basename(fn), "band", band, "neff %.4f eta %.3f te %s | scan %s" % (m["neff"], eta, [round(x, 2) for x in te], tried), flush=True); return
    print("NOT FIXED", os.path.basename(fn), tried, flush=True)

if __name__ == "__main__":
    out = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 3; bad = []
    for fn in sorted(glob.glob(out + "/*.json")):
        if fn.endswith(".bad.json"): continue
        if fn.endswith(".json") and "band" in json.load(open(fn)): continue
        r = json.load(open(fn)); t = r.get("tefrac")
        if t and ((r["pol"] == "TM" and t[1] < 0.5) or (r["pol"] == "TE" and t[0] < 0.5)): bad.append(fn)
    print(len(bad), "to fix", flush=True)
    with Pool(nw) as p: list(p.imap_unordered(fix, bad))
    print("DONE", flush=True)
