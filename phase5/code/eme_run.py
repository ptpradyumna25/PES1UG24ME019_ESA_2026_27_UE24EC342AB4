"""Phase-5 EME (own code): bidirectional mode-matching eigenmode expansion through the exact station geometry of the report.
usage: python eme_run.py CASE POL HF NMODES NCELL [sub|nosub] [lam_um] [order]
CASE: ronset | slabend | handoff (single abrupt steps, validation vs FDTD)
      bl (full bi-level coupler: facet -> thin taper -> ridge onset -> ridge taper -> slab end -> 450x220 wire)
      swgstrip (200 -> 450 nm strip taper of the SWG arm, starting from the 200 nm strip)
      swg (full SWG coupler, SWG section by 2nd-order Rytov EMT = calculation shortcut; device is the >=180 nm grating)
      swgsec (SWG section only, facet -> W300 f0.57 grating, EMT)
NCELL: cells per segment (staircase, midpoint geometry, widths/duty cycle linear between the stations of the report).
Output: one JSON line (results/phase5_validation/eme/*.jsonl)."""
import sys, os, json, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "/home/user/work/code/phase5")
import fdms as F, geom as G
CASE, POL, HF, NM, NC = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
SUB = (sys.argv[6] if len(sys.argv) > 6 else "sub") == "sub"
LAM = float(sys.argv[7]) if len(sys.argv) > 7 else 1.55
ORD = int(sys.argv[8]) if len(sys.argv) > 8 else 2
BC = "000A" if POL == "TE" else "000S"
yn, zn = F.make_grid(Y=12.5, ztop=9.0, sub=SUB, hf=HF); GR = F.Grid(yn, zn)

def lin(a, b, t): return a + (b - a) * t
def section(stations, Ls, geo, nq):
    """list of (geometry, length, shift-guess) cells for a tapered section; stations = parameter tuples, geo(params)->rects"""
    out = []
    for i, L in enumerate(Ls):
        a, b = stations[i], stations[i + 1]
        for k in range(NC):
            t = (k + 0.5) / NC
            out.append((geo(tuple(lin(x, y, t) for x, y in zip(a, b))), L / NC, lin(nq[i], nq[i + 1], t) + 0.01))
    return out
blg = lambda p: G.bl(*p)
swgg = lambda p: G.swg(p[0], p[1], LAM, ORD)
stg = lambda p: G.strip(p[0])

def build():
    """returns list of (rects, length); a length-0 region marks an abrupt station (facet / step)"""
    T, R, S, W = G.NEFF_BL_THIN[POL], G.NEFF_BL_RIDGE[POL], G.NEFF_STRIP[POL], G.NEFF_SWG[POL]
    if CASE == "ronset": return [(G.bl(0.15, 0.81, 0), 0, T[-1]), (G.bl(0.15, 0.81, 0.18), 0, R[0])]
    if CASE == "slabend": return [(G.bl(0.15, 0.81, 0.45), 0, R[-1]), (G.strip(0.45), 0, S[-1])]
    if CASE == "handoff": return [(G.swg(0.30, 240 / 420, LAM, ORD), 0, W[-1]), (G.strip(0.20), 0, S[0])]
    if CASE == "bl":
        c = [(G.bl(*G.BL_THIN[0]), 0, T[0])] + section(G.BL_THIN, G.BL_THIN_L, blg, T) + [(G.bl(*G.BL_THIN[-1]), 0, T[-1])]
        c += [(G.bl(*G.BL_RIDGE[0]), 0, R[0])] + section(G.BL_RIDGE, G.BL_RIDGE_L, blg, R) + [(G.bl(*G.BL_RIDGE[-1]), 0, R[-1]), (G.strip(0.45), 0, S[-1])]
        return c
    if CASE == "blthin":
        return [(G.bl(*G.BL_THIN[0]), 0, T[0])] + section(G.BL_THIN, G.BL_THIN_L, blg, T) + [(G.bl(*G.BL_THIN[-1]), 0, T[-1])]
    strip = [(G.strip(0.2), 0, S[0])] + section([(w,) for w in G.STRIP_W], G.STRIP_L, stg, S) + [(G.strip(0.45), 0, S[-1])]
    sw = [(G.swg(*G.SWG_ST[0], LAM, ORD), 0, W[0])] + section(G.SWG_ST, G.SWG_L, swgg, W) + [(G.swg(*G.SWG_ST[-1], LAM, ORD), 0, W[-1])]
    if CASE == "swgstrip": return strip
    if CASE == "swgsec": return sw
    if CASE == "swg": return sw + strip
    raise KeyError(CASE)

def work(args):
    i, rects, ng = args
    neff, E, H = F.solve(GR, rects, NM, sub=SUB, nguess=ng + 0.01, bc=BC, lam=LAM)
    if os.environ.get("CONJ"): E, H = F.power_normalise(E, H, GR.dA)
    return i, neff, E.astype(np.complex128), H.astype(np.complex128)

if __name__ == "__main__":
    t0 = time.time(); cells = build(); NW = int(os.environ.get("NW", "2"))
    S = None; prev = None; first = None; info = []
    with Pool(NW) as pool:
        for i, neff, E, H in pool.imap(work, [(i, c[0], c[2]) for i, c in enumerate(cells)]):
            i0 = F.fundamental(neff, E, GR, POL)
            info.append(dict(i=i, L=cells[i][1], n0=None if i0 is None else round(float(neff[i0].real), 5),
                             im0=None if i0 is None else float(neff[i0].imag)))
            if prev is None:
                first = (neff, E, H, i0); M = F.prop(neff, cells[i][1])
            else:
                Tj = (F.interface_T_conj if os.environ.get("CONJ") else F.interface_T)(prev[1], prev[2], E, H, GR.dA)
                sv = np.linalg.svd(Tj, compute_uv=False); info[-1]["smax"] = float(sv[0])
                if os.environ.get("CLIP") and sv[0] > 1:     # passivity: a junction cannot deliver more power than it receives
                    U, s_, Vh = np.linalg.svd(Tj, full_matrices=False); Tj = (U * np.minimum(s_, 1.0)) @ Vh
                v = Tj[:, prev[3]] if prev[3] is not None else None
                info[-1]["fund_to_fund_dB"] = None if v is None or i0 is None else float(-10 * np.log10(abs(v[i0]) ** 2))
                info[-1]["fund_to_kept"] = None if v is None else float(np.sum(abs(v) ** 2))
                M = F.prop(neff, cells[i][1]) @ Tj @ M
            prev = (neff, E, H, i0)
    neff0, E0, H0, j0 = first; neffN, EN, HN, iN = prev
    S21 = M
    T_mode = abs(S21[iN, j0]) ** 2                      # fundamental (first region) -> fundamental (last region)
    R_mode = None
    out = dict(clip=bool(os.environ.get("CLIP")), smax_max=max(i.get("smax", 0) for i in info), conj=bool(os.environ.get("CONJ")), case=CASE, pol=POL, hf=HF, nmodes=NM, ncell=NC, sub=SUB, lam=LAM, emt_order=ORD, ncross=len(cells),
               L_um=round(sum(c[1] for c in cells), 3), T_fund=T_mode, loss_fund_dB=-10 * np.log10(T_mode), R_fund=R_mode,
               n_first=info[0]["n0"], n_last=info[-1]["n0"], lowest_neff_kept_last=round(float(neffN.real.min()), 4))
    if CASE in ("bl", "swg", "swgsec"):
        eta, z0 = F.best_fibre(GR, E0[j0], H0[j0], POL)
        a = F.fibre_coeffs(GR, E0, H0, POL, z0)
        b = S21 @ a
        Tdev = abs(b[iN]) ** 2
        out.update(a0sq=float(abs(a[j0]) ** 2), T_via_fund_only=float(abs(S21[iN, j0] * a[j0]) ** 2), T_via_other_modes=float(abs(b[iN] - S21[iN, j0] * a[j0]) ** 2), top_a=[[float(neff0[j].real), float(abs(a[j]) ** 2)] for j in np.argsort(-abs(a))[:5]])
        out.update(facet_eta=eta, z0=z0, T_device=Tdev, loss_device_dB=-10 * np.log10(Tdev), fibre_power_in_kept_modes=float(np.sum(abs(a) ** 2)))
    out["sec"] = round(time.time() - t0, 1)
    print(json.dumps(out), flush=True)
    if os.environ.get("INFO"): json.dump(info, open(os.environ["INFO"], "w"))
