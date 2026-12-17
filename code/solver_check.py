"""Phase-1 follow-up (advisor): is the semi-vectorial FD solver xs.py (basis of the JOB EME chain) accurate, and is MPB converged?
usage (Colab, from /content/jack):  MPLBACKEND=Agg /content/meepenv/bin/python /content/code/solver_check.py OUTFILE
Parts
 A  xs.py grid convergence on the solid 180 x 220 nm tip, TE and TM, grid 10/5/2.5 nm and window 8/12 um
 B  MPB convergence (cell 10 res 40 vs cell 16 res 64) for tips 150/180/220 nm, TE and TM
 C  xs.py vs MPB on real EME slice cross-sections (Rytov SWG slices A, W and bridge-strip slices B), oxide all round
    (MPB uses the anisotropic Rytov tensor, xs.py the isotropic n_par: the difference is the cost of the xs.py approximations)
Acceptance bar chosen BEFORE looking:  |d n_eff| < 3e-3 and |d eta| < 0.01 for a slice to count as 'calibrated'."""
import sys, os, json, time
sys.path.insert(0, "/content/jack"); sys.path.insert(0, "/content/code")
import numpy as np, mpbx, xs
NSI, NOX = 3.476, 1.444
out = sys.argv[1]; res = []
def log(d):
    res.append(d); print(json.dumps(d), flush=True); json.dump(res, open(out, "w"))
# ---------------- A: FD grid convergence ----------------
for pol, guess in (("TE", 1.60), ("TM", 1.60)):
    for L, df in ((8e-6, 10e-9), (8e-6, 5e-9), (8e-6, 2.5e-9), (12e-6, 5e-9)):
        t = time.time()
        g = xs.XS(lam=1.55e-6, Lx=L, Ly=L, pml=2e-6, nsi=NSI, nox=NOX, dfx=df, dfy=df)
        b, E, c = g.guided([(0, 180e-9, NSI)], pol, guess, k=4, rcore=3e-6)
        log(dict(part="A", pol=pol, w_nm=180, L_um=L * 1e6, df_nm=df * 1e9, fd_neff=float(b.real / g.k0), fd_eta=float(g.overlap(E, 1.5e-6)), conc=float(c), sec=round(time.time() - t, 1)))
# ---------------- B: MPB convergence ----------------
for w in (150, 180, 220):
    for pol in ("TE", "TM"):
        for cell, rs in ((10, 40), (16, 64)):
            t = time.time()
            n, F, y, z, frac = mpbx.solve([(0, w * 1e-3, NSI)], pol, cell=(cell, cell), res=rs, nox=NOX)
            log(dict(part="B", pol=pol, w_nm=w, cell_um=cell, res=rs, mpb_neff=float(n), mpb_eta=float(mpbx.overlap(F, y, z, 1.5)), frac=float(frac), sec=round(time.time() - t, 1)))
# ---------------- C: slices ----------------
W0 = 5.2e-6       # fibre mode field radius for MFD 10.4 um
def fd_slice(rects, pol, guess):
    g = xs.XS(lam=1.55e-6, Lx=14e-6, Ly=14e-6, pml=3e-6, nsi=NSI, nox=NOX, dfx=10e-9, dfy=10e-9, dmax=200e-9)
    b, E, c = g.guided(rects, pol, guess, k=6, rcore=4e-6)
    return float(b.real / g.k0), float(g.overlap(E, W0))
def mpb_slice(rects_um, pol, guess):
    n, F, y, z, frac = mpbx.solve(rects_um, pol, cell=(16, 16), res=32, nox=NOX, kguess=guess)
    return float(n), float(mpbx.overlap(F, y, z, W0 * 1e6))
cases = []
for f in (0.25, 0.40, 0.60):
    npar, nperp = float(xs.n_par(f, NSI, NOX)), float(xs.n_perp(f, NSI, NOX))
    cases.append((f"A f={f}", [(0, 220e-9, npar)], [(0, 0.22, (npar, nperp))], 1.46))
nsw = float(xs.n_par(0.6, NSI, NOX)); nsw_perp = float(xs.n_perp(0.6, NSI, NOX))
for W in (260, 350, 450):
    cases.append((f"W {W}", [(0, W * 1e-9, nsw)], [(0, W * 1e-3, (nsw, nsw_perp))], 1.6))
for wb in (150, 300, 450):
    cases.append((f"B {wb}", [(0, 450e-9, nsw), (0, wb * 1e-9, NSI, nsw)], [(0, 0.45, (nsw, nsw_perp)), (0, wb * 1e-3, NSI)], 1.8))
for name, r_fd, r_mpb, guess in cases:
    for pol in ("TE", "TM"):
        t = time.time()
        try:
            nf, ef = fd_slice(r_fd, pol, guess + 0.1)
            nm, em = mpb_slice(r_mpb, pol, guess)
            log(dict(part="C", slice=name, pol=pol, fd_neff=nf, mpb_neff=nm, dn=nf - nm, fd_eta=ef, mpb_eta=em, deta=ef - em, sec=round(time.time() - t, 1)))
        except Exception as ex:
            log(dict(part="C", slice=name, pol=pol, error=repr(ex)[:200]))
print("ALL DONE", flush=True)
