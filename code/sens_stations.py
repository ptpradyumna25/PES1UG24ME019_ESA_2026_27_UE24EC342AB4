"""Bandwidth + fabrication-tolerance stations (own code, ESA 2026).  Full-vector MPB, same settings as the design stations
(2-D: cell 20 um, res 64; 3-D Bloch SWG: cell 20 um, rt 30 px/um transverse, 24 px per period), SiO2 all round, SMF w0 = 5.2 um (MFD 10.4 um
held fixed over wavelength: ASSUMPTION, stated in the report), fibre height scanned.  Each station: n_eff, eta (facet overlap), polarisation
fractions (family check: TE needs Ey > 0.5, TM needs Ez > 0.5; bands 1..4 scanned), substrate-leakage tail estimate at 3 um BOX evaluated at the
station wavelength (same formula as leak_tail.py), fields saved for junction overlaps.
Jobs (name = arm_param_value_pol):
  bilevel facet (thin t150, w180): lam 1.45/1.50/1.60/1.65; w 160/170/190; tL 140/160 (etch-depth error)
  bilevel abrupt steps with ridge-to-slab overlay dy = 20, 40 nm: ridge 180 on 810 slab (ridge onset) and ridge 450 on 810 slab (slab end)  [NO y-parity]
  SWG facet (W220, Lambda 420, block 180 nm): lam 1.50/1.60; W 200/240; block 160/200 nm; Si thickness 210/230 nm
usage: python sens_stations.py OUTDIR [nworkers] [only=bl|swg|ov]"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["MPLBACKEND"] = "Agg"
import sys, json, time
sys.path.insert(0, "/content/code")
import numpy as np
from multiprocessing import Pool
import meep as mp
from meep import mpb
import esa_mpb as E
mp.verbosity(0)
W0 = 5.2; NSI, NOX = E.NSI, E.NOX; TBOX = 3.0
ZS = (-0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5)

def leak(m, pol, n, lam):
    k0 = 2 * np.pi / lam; zs = -(0.11 + TBOX)
    Ef, Hf = m["E"], m["H"]
    if Ef.ndim == 4: Ef, Hf = Ef[m["ic"]], Hf[m["ic"]]
    y, zz = m["y"], m["z"]; dy = y[1] - y[0]; dz = zz[1] - zz[0]; iz = int(np.argmin(abs(zz - zs)))
    g = k0 * np.sqrt(max(n * n - NOX ** 2, 1e-9)); kz = k0 * np.sqrt(NSI ** 2 - n ** 2)
    F = Ef if pol == "TE" else Hf; I = np.abs(F) ** 2
    tot = I.sum() * dy * dz; line = I[:, iz, 1].sum() * dy
    if pol == "TE": a = (kz / k0) / n * 4 / (1 + (kz / g) ** 2) * line / tot
    else: a = (kz / k0) * n / NSI ** 2 * 4 / (1 + ((kz / g) * (NOX ** 2 / NSI ** 2)) ** 2) * line / tot
    return float(4.343e3 * a)

def solve2d_band(rects, pol, band, lam, parity, nguess=1.5, cell=20, res=64):
    ms = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0, cell, cell)), geometry=E._geom(rects), default_material=mp.Medium(index=NOX),
                        resolution=res, num_bands=band)
    k = ms.find_k(parity, 1 / lam, band, band, mp.Vector3(1), 1e-6, nguess / lam, NOX / lam * 0.98, NSI / lam)
    Ef = np.squeeze(ms.get_efield(band, bloch_phase=False)); Hf = np.squeeze(ms.get_hfield(band, bloch_phase=False))
    ny, nz = Ef.shape[:2]
    y = (np.arange(ny) + 0.5) / ny * cell - cell / 2; z = (np.arange(nz) + 0.5) / nz * cell - cell / 2
    return dict(neff=float(k[0] * lam), E=Ef, H=Hf, y=y, z=z, pol=pol)

def bl_rects(tL, wl, wr, dy=0.0):
    r = [dict(yc=0, zc=-0.11 + tL / 2, w=wl, t=tL, n=NSI)]
    if wr > 0:
        hr = 0.22 - tL; r.append(dict(yc=dy, zc=-0.11 + tL + hr / 2, w=wr, t=hr, n=NSI))
    return r

def solve_family(rects, pol, lam, sym=True, nguess=1.5):
    par = E._parity(pol, False) if sym else mp.NO_PARITY
    tried = []
    for band in ((1, 2, 3, 4) if sym else (1, 2, 3, 4, 5, 6)):
        try:
            m = solve2d_band(rects, pol, band, lam, par, nguess=nguess)
        except Exception as ex:
            tried.append((band, repr(ex)[:60])); continue
        te = E.te_frac(m); frac = te[0] if pol == "TE" else te[1]
        tried.append((band, round(m["neff"], 4), [round(x, 3) for x in te]))
        if frac > 0.5: return m, band, te, tried
    return None, None, None, tried

def JOBS():
    J = []
    for pol in ("TE", "TM"):
        for lam in (1.45, 1.50, 1.60, 1.65): J.append((f"bl_lam{lam:.2f}_{pol}", "bl", dict(tL=0.15, wl=0.18, wr=0, lam=lam), pol))
        for w in (0.16, 0.17, 0.19): J.append((f"bl_w{int(w*1e3)}_{pol}", "bl", dict(tL=0.15, wl=w, wr=0, lam=1.55), pol))
        for tL in (0.14, 0.16): J.append((f"bl_tL{int(tL*1e3)}_{pol}", "bl", dict(tL=tL, wl=0.18, wr=0, lam=1.55), pol))
        for dy in (0.0, 0.02, 0.04):
            J.append((f"ov_r180_dy{int(dy*1e3)}_{pol}", "ov", dict(tL=0.15, wl=0.81, wr=0.18, dy=dy, lam=1.55), pol))
            J.append((f"ov_r450_dy{int(dy*1e3)}_{pol}", "ov", dict(tL=0.15, wl=0.81, wr=0.45, dy=dy, lam=1.55), pol))
        J.append((f"ov_thin810_{pol}", "ov", dict(tL=0.15, wl=0.81, wr=0, dy=0, lam=1.55), pol))
        J.append((f"ov_strip450_{pol}", "ov", dict(tL=0.22, wl=0.45, wr=0, dy=0, lam=1.55), pol))
        for lam in (1.45, 1.50, 1.60, 1.65): J.append((f"swg_lam{lam:.2f}_{pol}", "swg", dict(W=0.22, blk=0.18, H=0.22, lam=lam), pol))
        for W in (0.20, 0.24): J.append((f"swg_W{int(W*1e3)}_{pol}", "swg", dict(W=W, blk=0.18, H=0.22, lam=1.55), pol))
        for b in (0.16, 0.20): J.append((f"swg_blk{int(b*1e3)}_{pol}", "swg", dict(W=0.22, blk=b, H=0.22, lam=1.55), pol))
        for H in (0.21, 0.23): J.append((f"swg_H{int(H*1e3)}_{pol}", "swg", dict(W=0.22, blk=0.18, H=H, lam=1.55), pol))
    return J

def do(job):
    name, kind, p, pol = job
    fn = f"{OUT}/{name}.json"
    if os.path.exists(fn): return
    t0 = time.time(); r = dict(name=name, kind=kind, pol=pol, **p)
    try:
        lam = p["lam"]
        if kind in ("bl", "ov"):
            sym = not (kind == "ov" and p["dy"] != 0)
            if kind == "ov" and p["tL"] == 0.22:
                rects = [dict(yc=0, zc=0, w=p["wl"], t=0.22, n=NSI)]
            else:
                rects = bl_rects(p["tL"], p["wl"], p["wr"], p.get("dy", 0.0))
            m, band, te, tried = solve_family(rects, pol, lam, sym=sym, nguess=1.5 if kind == "bl" else 1.8)
            r["scan"] = tried
            if m is None: raise RuntimeError("no mode of the right family")
            eta, z0 = E.best_overlap(m, W0, zs=ZS)
            r.update(neff=m["neff"], band=band, tefrac=te, eta=eta, z0=z0, leak_dBmm=leak(m, pol, m["neff"], lam) if m["neff"] < 1.7 else 0.0)
            np.savez_compressed(f"{OUT}/{name}.npz", E=m["E"].astype(np.complex64), H=m["H"].astype(np.complex64), y=m["y"], z=m["z"])
        else:
            LAM = 0.42
            m = E.solve3d_bloch(LAM, [dict(xc=0, yc=0, zc=0, lx=p["blk"], w=p["W"], t=p["H"], n=NSI)], pol, lam=lam, cell=(20, 20), res=(24.0 / LAM, 30, 30), nguess=1.46)
            nx = m["E"].shape[0]; ic = nx // 2; m["ic"] = ic
            eta, z0 = E.best_overlap(m, W0, zs=ZS, plane=ic)
            te = E.te_frac(dict(E=m["E"][ic]))
            r.update(nB=m["nB"], eta=eta, z0=z0, tefrac=te, leak_dBmm=leak(m, pol, m["nB"], lam))
    except Exception as ex:
        r["error"] = repr(ex)[:200]
    r["sec"] = round(time.time() - t0, 1)
    json.dump(r, open(fn, "w")); print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k != "scan"}), flush=True)

if __name__ == "__main__":
    OUT = sys.argv[1]; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 4; only = sys.argv[3] if len(sys.argv) > 3 else None
    os.makedirs(OUT, exist_ok=True)
    jobs = [j for j in JOBS() if (only is None or j[1] == only)]
    jobs.sort(key=lambda j: 0 if j[1] == "swg" else 1)      # slow 3-D jobs first
    print(len(jobs), "jobs", flush=True)
    with Pool(NW) as pl: list(pl.imap_unordered(do, jobs))
    print("ALL DONE", flush=True)
