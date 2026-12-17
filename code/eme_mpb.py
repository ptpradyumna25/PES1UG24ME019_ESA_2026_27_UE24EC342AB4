"""Full-vector eigenmode-expansion (coupled-local-mode) propagation on MPB modes.
Same continuous-junction scheme as the JOB eme2.py (expm(logm(U)/m) steps, phases of the local betas in between) but with
(i) FULL-VECTOR MPB modes (guided + the first box 'radiation' modes of the periodic cell, which stand in for the radiation continuum) instead of the semi-vectorial FD modes,
(ii) the Poynting mode-matching junction matrix T_jk = 1/2 [ int E_j'* x H_k + int E_k x H_j'* ] . x  for unit-power modes,
(iii) loss diagnostics: 1 - sum_j |T_j0|^2 is the power sent into modes NOT kept (truncation), reported per junction.
No absorber exists in MPB, so power in the box modes is not removed; it is only counted as lost when it is not in mode 0 at the end (T_taper = |a_0(L)|^2).
Substrate leakage is NOT in this file (separate estimate).
usage  python eme_mpb.py solve  OUTDIR PATH  [nworkers] [nbands] [cell] [res]    -> OUTDIR/st_<i>_<pol>.npz
       python eme_mpb.py run    OUTDIR PATH  pol L_um...                         -> T_taper for each L (adiabatic profile)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = os.environ.get(v, "1")
os.environ["MPLBACKEND"] = "Agg"
import sys, json, time
sys.path.insert(0, "/content/code")
import numpy as np
from scipy.linalg import logm, expm

# ---------------- path definitions: list of dict(sec, tL, wl, wr, p)   (p = monotone parameter used for the 'linear' profile) -----------------
def path_thin(tL=0.15, w0=0.18, w1=0.54, n=24):
    ws = np.linspace(w0, w1, n)
    return [dict(sec="T", tL=tL, wl=float(w), wr=0.0, p=float(w)) for w in ws]

def path_ridge(tL=0.15, ws=0.54, wr0=0.18, wr1=0.45, n=12):
    return [dict(sec="R", tL=tL, wl=ws, wr=float(w), p=float(w)) for w in np.linspace(wr0, wr1, n)]

def get_path(name):
    if name == "bl150":      # bi-level candidate: thin level 150 nm, 180 -> 540 nm, then ridge 180 -> 450 on the 540 nm strip (junction thin -> ridge is abrupt: ridge appears at 180 nm width)
        return path_thin(0.15, 0.18, 0.54, 24) + path_ridge(0.15, 0.54, 0.18, 0.45, 12)
    raise KeyError(name)

# ---------------- station mode sets -----------------
def solve_station(args):
    out, i, st, pol, nb, cell, res = args
    fn = f"{out}/st_{i:03d}_{pol}.npz"
    if os.path.exists(fn): return i, pol, "skip"
    import esa_mpb as E, bilevel_stations as B
    t0 = time.time()
    m = E.solve2d_modes(B.rects(st["tL"], st["wl"], st["wr"]), pol, nbands=nb, cell=(cell, cell), res=res, nguess=1.46, zsym=False)
    np.savez_compressed(fn, beta=m["beta"], neff=m["neff"], E=m["E"], H=m["H"], y=m["y"], z=m["z"])
    print(i, pol, st["sec"], round(st["wl"], 3), round(st["wr"], 3), "neff", np.round(m["neff"][:4], 5), round(time.time() - t0, 1), "s", flush=True)
    return i, pol, "ok"

def cross(E, H):           # (E x H*) . x_hat per pixel, arrays (..., 3)
    return E[..., 1] * np.conj(H[..., 2]) - E[..., 2] * np.conj(H[..., 1])

def load_station(out, i, pol):
    z = np.load(f"{out}/st_{i:03d}_{pol}.npz")
    E = z["E"].astype(np.complex128); H = z["H"].astype(np.complex128)
    P = np.real(np.sum(cross(E, H), axis=(1, 2)))               # power of each mode
    s = 1 / np.sqrt(np.abs(P)); E = E * s[:, None, None, None]; H = H * s[:, None, None, None]
    return z["beta"].copy(), E, H

def junction(Ea, Ha, Eb, Hb):
    """T[j,k] = amplitude of mode j of station b excited by unit mode k of station a (modes unit power)"""
    # int E_j(b)* x H_k(a) . x = sum conj(Ebj_y) Hak_z - conj(Ebj_z) Hak_y
    C1 = np.einsum("jyz,kyz->jk", np.conj(Eb[..., 1]), Ha[..., 2]) - np.einsum("jyz,kyz->jk", np.conj(Eb[..., 2]), Ha[..., 1])
    # int E_k(a) x H_j(b)* . x
    C2 = np.einsum("kyz,jyz->jk", Ea[..., 1], np.conj(Hb[..., 2])) - np.einsum("kyz,jyz->jk", Ea[..., 2], np.conj(Hb[..., 1]))
    return 0.5 * (C1 + C2)

def assemble(out, n_st, pol, nuse):
    B, U, K, TR, prev = [], [], [], [], None
    for i in range(n_st):
        b, E, H = load_station(out, i, pol); b = b[:nuse].real.copy(); E = E[:nuse]; H = H[:nuse]
        if prev is not None:
            T = junction(prev[1], prev[2], E, H)
            ph = np.diag(T) / np.maximum(np.abs(np.diag(T)), 1e-12)
            E = E * np.conj(ph)[:, None, None, None]; H = H * np.conj(ph)[:, None, None, None]
            T = T * np.conj(ph)[:, None]
            TR.append(float(1 - np.sum(np.abs(T[:, 0]) ** 2)))            # power from mode 0 not captured by the kept modes of the next station
            u, _, vh = np.linalg.svd(T); Uj = u @ vh
            U.append(Uj); K.append(logm(Uj))
        B.append(b); prev = (b, E, H)
    return B, U, K, TR

def propagate(B, U, K, dz):
    a = np.zeros(len(B[0]), complex); a[0] = 1
    for j in range(len(B) - 1):
        if dz[j] <= 0: a = U[j] @ a; continue
        dbmax = np.max(np.abs(B[j] - B[j][0])) + 1e-9
        m = int(np.ceil(dz[j] / min(0.5, 0.3 / dbmax))); d = dz[j] / m
        Um = expm(K[j] / m)
        for s in range(m):
            t = (s + 0.5) / m; ph = np.exp(1j * ((1 - t) * B[j] + t * B[j + 1]) * d / 2)
            a = ph * (Um @ (ph * a))
    return a

def profile(B, K, L, abrupt=()):
    n = len(B) - 1; w = np.zeros(n)
    for j in range(n):
        db = np.abs(0.5 * (B[j][0] + B[j + 1][0]) - 0.5 * (B[j][1:] + B[j + 1][1:]))
        w[j] = np.sum(np.abs(K[j][1:, 0]) / db)
    for j in abrupt: w[j] = 0
    return L * w / w.sum()

if __name__ == "__main__":
    cmd, out, name = sys.argv[1:4]
    path = get_path(name)
    if cmd == "solve":
        from multiprocessing import Pool
        nw = int(sys.argv[4]) if len(sys.argv) > 4 else 8; nb = int(sys.argv[5]) if len(sys.argv) > 5 else 10
        cell = float(sys.argv[6]) if len(sys.argv) > 6 else 20; res = int(sys.argv[7]) if len(sys.argv) > 7 else 32
        os.makedirs(out, exist_ok=True)
        jobs = [(out, i, st, pol, nb, cell, res) for i, st in enumerate(path) for pol in ("TE", "TM")]
        with Pool(nw) as p: list(p.imap_unordered(solve_station, jobs))
        print("ALL DONE", flush=True)
    elif cmd == "run":
        pol = sys.argv[4]; Ls = [float(x) for x in sys.argv[5:]]
        nuse = int(os.environ.get("NUSE", "10"))
        B, U, K, TR = assemble(out, len(path), pol, nuse)
        ab = [j for j in range(len(path) - 1) if path[j]["sec"] != path[j + 1]["sec"]]
        print("truncation loss per junction (max, mean):", max(TR), np.mean(TR), "abrupt junctions:", ab)
        res = {}
        for L in Ls:
            dz = profile(B, K, L * 1e-6 / 1e-6, ab)   # um
            a = propagate(B, U, K, dz); res[L] = float(abs(a[0]) ** 2)
            print(f"{pol} L={L:g} um  T_taper={res[L]:.4f}  ({10*np.log10(max(res[L],1e-9)):.3f} dB)  |a0|^2 + others = {np.sum(abs(a)**2):.4f}", flush=True)
        json.dump(res, open(f"{out}/T_{pol}.json", "w"))
