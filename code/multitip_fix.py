"""Re-solve multitip stations whose MPB mode has the wrong polarization family (TE with Ey<0.5 or TM with Ez<0.5),
by taking the first band 2..5 of the symmetry class with the right family (same fix as mode_fix.py). Old file kept as .bad.json.
usage: python multitip_fix.py OUTDIR [nworkers]"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["MPLBACKEND"] = "Agg"
import sys, json, glob, time
sys.path.insert(0, "/content/code")
import numpy as np
import meep as mp
from meep import mpb
from multiprocessing import Pool
import esa_mpb as E
import multitip_stations as M
W0 = 5.2
def solve_band(rects, pol, band, nguess, cell=20, res=64, lam=1.55):
    ms = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0, cell, cell)), geometry=E._geom(rects), default_material=mp.Medium(index=E.NOX), resolution=res, num_bands=band)
    k = ms.find_k(E._parity(pol, False), 1 / lam, band, band, mp.Vector3(1), 1e-6, nguess / lam, E.NOX / lam * 0.98, E.NSI / lam)
    Ef = np.squeeze(ms.get_efield(band, bloch_phase=False)); Hf = np.squeeze(ms.get_hfield(band, bloch_phase=False))
    ny, nz = Ef.shape[:2]
    y = (np.arange(ny) + 0.5) / ny * cell - cell / 2; z = (np.arange(nz) + 0.5) / nz * cell - cell / 2
    return dict(neff=float(k[0] * lam), E=Ef, H=Hf, y=y, z=z, pol=pol)
CASE = {c[0]: c for c in M.CASES}
def fix(fn):
    r = json.load(open(fn)); pol = r["pol"]
    if "error" in r or "band" in r: return
    te = r["tefrac"]; frac = te[1] if pol == "TM" else te[0]
    if frac > 0.5: return
    _, n, wt, g = CASE[r["name"]]; t0 = time.time(); tried = []; best = None
    for band in (2, 3, 4, 5):
        try: m = solve_band(M.rects(n, wt, g), pol, band, 1.7)
        except Exception as ex: tried.append((band, repr(ex)[:60])); continue
        t = E.te_frac(m); f = t[1] if pol == "TM" else t[0]
        tried.append((band, round(m["neff"], 4), [round(x, 2) for x in t]))
        if f > 0.5: best = (m, band, t); break
    if best is None:
        print("NOFIX", r["name"], pol, tried, flush=True); return
    m, band, t = best
    eta, z0 = E.best_overlap(m, W0, zs=(-0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5))
    os.replace(fn, fn.replace(".json", ".bad.json"))
    r2 = dict(r); r2.update(neff=m["neff"], eta=eta, z0=z0, tefrac=t, band=band, scanned=tried, sec=round(time.time() - t0, 1))
    json.dump(r2, open(fn, "w")); print("FIXED", r["name"], pol, "band", band, "neff", round(m["neff"], 4), "eta", round(eta, 4), "tefrac", [round(x, 2) for x in t], flush=True)
if __name__ == "__main__":
    OUT = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    fs = sorted(f for f in glob.glob(OUT + "/*.json") if not f.endswith(".bad.json"))
    with Pool(NW) as p: list(p.imap_unordered(fix, fs))
    print("FIX DONE", flush=True)
