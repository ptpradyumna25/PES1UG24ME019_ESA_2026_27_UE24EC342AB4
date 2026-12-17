"""Taper-length optimisation per arm (own maths, ESA 2026).  Runs locally on the exact-text station results.

Model (labelled ESTIMATED in the report):
 * A continuous taper is cut into the sampled segments i (station i -> i+1).  MPB gives the power overlap T_i of the two local
   fundamental modes (full-vector Poynting overlap).  If the segment is made abruptly the power lost from the fundamental mode is
   (1 - T_i).  Spread linearly over a length L_i, first-order coupled-mode theory with a constant coupling coefficient
   kappa = sqrt(1-T_i)/L_i to radiation whose phase mismatch is at least  dbeta_i = k0 (n_eff,i - n_clad)  (Love's criterion:
   the nearest radiation mode sits at the cladding light line) gives
        P_i(L) = (1 - T_i) * sinc^2(dbeta_i L / 2)   ->  envelope  (1 - T_i) * 4 / (dbeta_i L)^2  for dbeta L >> 1.
   We use the smooth interpolation  P_i(L) = (1 - T_i) / (1 + (dbeta_i L / 2)^2), which has the right abrupt and adiabatic limits
   and does not exploit the sinc zeros (radiation is a continuum, so the zeros wash out).
 * Substrate leakage along the segment: alpha_i L_i (alpha in 1/um power units = dB/mm / 4342.9; segment mean of the end stations;
   field-tail estimate, 1-D validated, factor ~2).
 * Segment loss  l_i(L) = P_i(L) + alpha_i L.  In the adiabatic limit dl/dL = 0 gives the closed form
        L_i* = ( 8 (1 - T_i) / (dbeta_i^2 alpha_i) )^(1/3),     l_i* = (3/2) alpha_i L_i*.
 * One geometry serves both polarisations, so the lengths are common: we minimise  L_TE,dB + L_TM,dB  (sum of the two total losses
   in dB) numerically, and also report the TE-only and TM-only optima to show the trade-off.
Abrupt steps (facet, ridge onset, slab end, SWG hand-off) are added separately (they are not continuous segments).
usage: python taper_opt.py  -> prints tables, writes results/phase3/taper_opt.json
"""
import json, numpy as np
from scipy.optimize import minimize

NCL = 1.444; K0 = 2 * np.pi / 1.55
dBmm_to_um = 1 / 4342.9
APROP_dBcm = 2.0   # ASSUMED background propagation loss (sidewall scattering etc.), added to every segment; sensitivity run with 0 and 4
import sys
if len(sys.argv) > 1: APROP_dBcm = float(sys.argv[1])
LSCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0   # multiplies the ESTIMATED substrate leakage (factor-2 uncertainty test)
TBOX = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0   # BOX thickness (um): leakage rescaled per station by exp(-2 gamma (TBOX-3)), gamma = k0 sqrt(n^2-n_ox^2) (tail law of eq:leak)

# ---- bi-level thin-strip path t150 (stations 180,200,...,810 nm) + ridge path on the 810 slab (exact text junc_bl2.txt; leak_tail_bilevel_t150.csv)
bl_w = [180, 200, 220, 250, 300, 350, 400, 450, 540, 650, 810]
bl = {
 "TE": dict(T=[0.90894, 0.94736, 0.92609, 0.89601, 0.95597, 0.98743, 0.99859, 1.00222, 0.99963, 0.99106],
            n=[1.4469, 1.4522, 1.4627, 1.4937, 1.5990, 1.7455, 1.8915, 2.0117, 2.1624, 2.2751, 2.3667],
            a=[0.8219, 0.6603, 0.2632, 0.01998, 6.0e-5, 0, 0, 0, 0, 0, 0]),
 "TM": dict(T=[0.96358, 0.97507, 0.96997, 0.96348, 0.98002, 0.98960, 0.99419, 0.99147, 0.99589, 0.99814],
            n=[1.4450, 1.4456, 1.4466, 1.4486, 1.4530, 1.4590, 1.4660, 1.4735, 1.4872, 1.5032, 1.5231],
            a=[2.96, 3.916, 4.526, 4.546, 3.262, 1.816, 0.928, 0.4496, 0.1363, 0.04608, 0.01169]),
}
# ridge 180 -> 450 on the 810 slab (stations R0..R6); leakage negligible (n_eff >= 1.63 TM, >= 2.44 TE): set 0
blr = {
 "TE": dict(T=[0.99983, 0.99993, 0.99990, 1.00008, 1.00011, 1.00013], n=[2.4426, 2.4689, 2.4937, 2.5226, 2.5517, 2.5801, 2.6056], a=[0] * 7),
 "TM": dict(T=[0.99645, 0.99787, 0.99815, 0.99929, 0.99967, 0.99939], n=[1.6259, 1.6484, 1.6691, 1.6915, 1.7168, 1.7440, 1.7719], a=[0] * 7),
}
bl_abrupt = {"TE": [0.99924, 0.97011], "TM": [0.88259, 0.85989]}   # ridge onset, slab end (MPB overlap; FDTD check pending)
bl_eta = {"TE": 0.747, "TM": 0.883}

# ---- SWG path, RE-ROUTED 15 Dec 21:55: stations swgA_0..4 only (W220 f0.4286 -> W300 f0.5714; exact text junc_swg.txt Poynting T),
#      then the FDTD-checked hand-off W300 SWG -> 200x220 strip, then a solid strip taper 200 -> 450 nm (strip_taper.log, exact text).
#      (The original W450 hand-off is ~3 dB TE by FDTD: documented failure, not used.)
sw = {
 "TE": dict(T=[0.9249, 0.9626, 0.8883, 0.9354],
            n=[1.4453, 1.4468, 1.4494, 1.4625, 1.4918],
            a=[0.588, 0.776, 0.745, 0.246, 0.0223]),
 "TM": dict(T=[0.9218, 0.9614, 0.9608, 0.9860],
            n=[1.4452, 1.4466, 1.4490, 1.4542, 1.4597],
            a=[3.26, 4.38, 4.22, 2.70, 1.56]),
}
strip = {   # widths 200, 220, 250, 280, 300, 350, 400, 450 nm (220 nm thick, MPB res 64)
 "TE": dict(T=[0.96315, 0.94352, 0.96280, 0.98982, 0.98073, 1.00021, 1.00192],
            n=[1.4784, 1.5124, 1.5987, 1.7267, 1.8254, 2.0488, 2.2233, 2.3503],
            a=[0.06518, 0.005426, 4.216e-5, 1.412e-4, 1.322e-4, 0, 0, 0]),
 "TM": dict(T=[0.99410, 0.99135, 0.99553, 0.99855, 0.99548, 0.99816, 0.99950],
            n=[1.4950, 1.5119, 1.5407, 1.5699, 1.5907, 1.6407, 1.6880, 1.7301],
            a=[0.06466, 0.01728, 0.002149, 2.953e-4, 9.19e-5, 9.625e-6, 8.445e-7, 1.257e-7]),
}
sw_eta = {"TE": 0.883, "TM": 0.886}

def segs(d):
    T = np.clip(np.array(d["T"]), 0, 1.0)
    n = np.array(d["n"]); g = 2 * np.pi / 1.55 * np.sqrt(np.maximum(n ** 2 - 1.444 ** 2, 0))
    a = (LSCALE * np.array(d["a"]) * np.exp(-2 * g * (TBOX - 3.0)) + APROP_dBcm / 10) * dBmm_to_um
    nm = 0.5 * (n[:-1] + n[1:]); am = 0.5 * (a[:-1] + a[1:])
    return 1 - T, K0 * (nm - NCL), am

def seg_loss(L, m, db, am):
    P = m / (1 + (db * L / 2) ** 2)
    return P + am * L                    # power fraction lost per segment (small-loss: dB ~ 4.343 * this)

def total_dB(L, m, db, am):
    t = np.prod((1 - m / (1 + (db * L / 2) ** 2)) * np.exp(-am * L))
    return -10 * np.log10(t)

def optimise(arm):
    S = {p: segs(arm[p]) for p in ("TE", "TM")}
    nseg = len(S["TE"][0])
    out = {}
    # closed form per pol (adiabatic limit), for the record
    for p in ("TE", "TM"):
        m, db, am = S[p]
        with np.errstate(divide="ignore"):
            Lc = np.where((am > 0) & (m > 0), (8 * m / (db ** 2 * np.maximum(am, 1e-30))) ** (1 / 3), np.inf)
        out[f"Lstar_closed_{p}"] = Lc.tolist()
    def f(x, w):
        L = np.exp(x)
        return sum(w[p] * total_dB(L, *S[p]) for p in ("TE", "TM"))
    for name, w in (("both", {"TE": 1, "TM": 1}), ("TE_only", {"TE": 1, "TM": 0}), ("TM_only", {"TE": 0, "TM": 1})):
        x0 = np.log(np.full(nseg, 50.0))
        r = minimize(f, x0, args=(w,), method="L-BFGS-B", bounds=[(np.log(1.0), np.log(3000.0))] * nseg)
        L = np.exp(r.x)
        out[name] = dict(L=L.tolist(), Ltot=float(L.sum()),
                         TE_dB=float(total_dB(L, *S["TE"])), TM_dB=float(total_dB(L, *S["TM"])),
                         TE_mis_dB=float(-10 * np.log10(np.prod(1 - S["TE"][0] / (1 + (S["TE"][1] * L / 2) ** 2)))),
                         TM_mis_dB=float(-10 * np.log10(np.prod(1 - S["TM"][0] / (1 + (S["TM"][1] * L / 2) ** 2)))),
                         TE_leak_dB=float(10 * np.log10(np.e) * np.sum(S["TE"][2] * L)), TM_leak_dB=float(10 * np.log10(np.e) * np.sum(S["TM"][2] * L)))
    # loss vs total length for a uniform scaling of the "both" profile (for a figure)
    Lb = np.array(out["both"]["L"]); sc = np.logspace(-1.5, 1, 40)
    out["scan"] = dict(Ltot=(Lb.sum() * sc).tolist(), TE=[float(total_dB(Lb * s, *S["TE"])) for s in sc], TM=[float(total_dB(Lb * s, *S["TM"])) for s in sc])
    return out

if __name__ == "__main__":
    res = {}
    for nm, arm in (("bilevel_thin", bl), ("swg", sw)):
        o = optimise(arm); res[nm] = o
        print(f"== {nm}")
        for k in ("both", "TE_only", "TM_only"):
            v = o[k]
            print(f"  {k:8s} Ltot={v['Ltot']:7.0f} um  TE={v['TE_dB']:.3f} dB (mis {v['TE_mis_dB']:.3f}, leak {v['TE_leak_dB']:.3f})  "
                  f"TM={v['TM_dB']:.3f} dB (mis {v['TM_mis_dB']:.3f}, leak {v['TM_leak_dB']:.3f})")
            print("     L_i =", " ".join(f"{x:.0f}" for x in v["L"]))
        for p in ("TE", "TM"):
            print(f"  closed-form L*_{p} =", " ".join("inf" if not np.isfinite(x) else f"{x:.0f}" for x in o[f"Lstar_closed_{p}"]))
    for nm, arm in (("bilevel_ridge", blr), ("swg_strip", strip)):
        o = optimise(arm); res[nm] = o
        v = o["both"]
        print(f"== {nm}  both Ltot={v['Ltot']:.0f}  TE={v['TE_dB']:.4f}  TM={v['TM_dB']:.4f}  L_i=", " ".join(f"{x:.0f}" for x in v["L"]))
    import os
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "phase3", f"taper_opt_p{APROP_dBcm:g}_L{LSCALE:g}" + ("" if TBOX == 3.0 else f"_box{TBOX:g}") + ".json"), "w"), indent=1)
