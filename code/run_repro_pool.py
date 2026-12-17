"""Resumable 8-worker pool that reproduces the JACKFRUIT numerical inputs on Colab (code of record: run_repro_pool.py).
Uses the ORIGINAL xs.py / eme2.py / final.py unchanged (copied into WD) and the same calls as the original facet.py, split into tasks:
  eme   : eme2.compute(pol, lam, part, nparts)  -> WD/em_<pol>_<lam>/*.npz   (one file per slice, skips existing)
  facet : one (lam, pol, substrate) row of facet.py -> WD/rows/facet_<lam>_<pol>_<sub>.json
  leak  : leakage vs duty cycle for one (lam, pol) as in facet.py -> WD/rows/leak_<lam>_<pol>.json
  orange: ORANGE tip-width overlap (MPB full vector + xs.py semi-vectorial) via orange_tip.py
Order = priority: all 1550 nm tasks first (headline numbers), then 1500/1600, then 1520/1540/1560/1580.
usage: python run_repro_pool.py WD [nworkers]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["MPLBACKEND"] = "Agg"
import sys, json, time, subprocess
import numpy as np
from multiprocessing import Pool

WD = os.path.abspath(sys.argv[1]); NW = int(sys.argv[2]) if len(sys.argv) > 2 else 8
os.chdir(WD); sys.path.insert(0, WD)
os.makedirs("rows", exist_ok=True)
import xs, eme2

F0, Y0 = 0.25, 1.75e-6
def mfd(lam): return 9.2e-6 + (10.4e-6 - 9.2e-6) * (lam - 1.31e-6) / (1.55e-6 - 1.31e-6)
def G(lam): return xs.XS(lam=lam, Lx=30e-6, tbox=3e-6, ttop=8e-6, kappa=0.15, kappa_sub=3.0, pml=4e-6, xf=0.4e-6, dmax=200e-9, dmaxy=45e-9, tsub=6e-6, tair=5e-6)

def t_eme(pol, lam_nm, part, nparts):
    eme2.compute(pol, lam_nm * 1e-9, part, nparts)

def t_facet(lam_nm, pol, sub):
    fn = f"rows/facet_{lam_nm}_{pol}_{sub}.json"
    if os.path.exists(fn): return
    lam = lam_nm * 1e-9; g = G(lam); s = True if sub == "True" else "air"
    b, E, c = g.guided([(0, 220e-9, xs.n_par(F0, g.nsi, g.nox))], pol, g.nox - 0.0007, k=12, rcore=3e-6, substrate=s)
    n = float(b.real / g.k0)
    row = [float(lam), pol, str(s), n, float(g.overlap(E, mfd(lam) / 2, Y0)), 4 * n / (1 + n) ** 2, float(xs.leak_db_per_um(b) * 1e3), float(c)]
    json.dump(row, open(fn, "w")); print("facet", row, flush=True)

def t_leak(lam_nm, pol):
    fn = f"rows/leak_{lam_nm}_{pol}.json"
    if os.path.exists(fn): return
    lam = lam_nm * 1e-9; g = G(lam); ng = None; rows = []
    for f in eme2.F_A:
        guess = (g.nox - 0.0007) if ng is None else ng + 0.0003
        b, E, c = g.guided([(0, 220e-9, xs.n_par(f, g.nsi, g.nox))], pol, guess, k=12, rcore=3e-6)
        ng = float(b.real / g.k0)
        rows.append([float(lam), pol, f, ng, float(xs.leak_db_per_um(b) * 1e3), float(c)])
    json.dump(rows, open(fn, "w")); print("leak", lam_nm, pol, "done", flush=True)

def t_orange(w):
    subprocess.run([sys.executable, "/content/code/orange_tip.py", "/content/out/orange", str(w), str(w), "10"], check=True)

def run(task):
    t = time.time()
    try:
        {"eme": t_eme, "facet": t_facet, "leak": t_leak, "orange": t_orange}[task[0]](*task[1:])
        msg = "ok"
    except Exception as e:
        msg = "ERROR " + repr(e)
    print(f"[{time.strftime('%H:%M:%S')}] {task} {msg} {time.time()-t:.0f}s", flush=True)
    return task, msg

if __name__ == "__main__":
    tasks = []
    for lam in (1550, 1500, 1600, 1520, 1540, 1560, 1580):
        for pol in ("TE", "TM"):
            for part in range(4): tasks.append(("eme", pol, lam, part, 4))
        for pol in ("TE", "TM"):
            for sub in ("air", "True"): tasks.append(("facet", lam, pol, sub))
        if lam in (1550, 1500, 1600):
            for pol in ("TE", "TM"): tasks.append(("leak", lam, pol))
        if lam == 1550:
            tasks += [("orange", w) for w in range(100, 301, 10)]
    print(len(tasks), "tasks, workers", NW, flush=True)
    with Pool(NW) as p:
        for _ in p.imap_unordered(run, tasks, chunksize=1): pass
    print("ALL DONE", flush=True)
