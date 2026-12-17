"""Facet-angle sensitivity of one station's facet mode (esa_angle model).
usage: python angle_run.py STATION_BASE OUTJSON [w0]       STATION_BASE like /content/out/bilevel/thin_t150_00   (needs _TE/_TM .json + .npz)
For each polarisation: in-plane tilt (dq along y) and vertical tilt (dq along z); gap medium air (n_g = 1) and index-matched (n_g = 1.444);
nominal facet angle psi0 in (0, 8) deg, facet angle error scanned -3 ... +3 deg around psi0 (fibre fixed in space, aligned to psi0).
NOTE: sign error in esa_angle.facet_curve fixed 2026-12-15 (advisor); matched index (n_g = n_eff) has slope coefficient ~0 -> no 1-dB edge in the scan (report slope_coeff, windows are NaN).
Output: for each case the list of (dpsi, eta_mode, T_fresnel, CE) and the 1-dB-from-peak half-window (deg) found by interpolation."""
import sys, json, numpy as np
sys.path.insert(0, "/content/code")
import esa_angle as A

base, outj = sys.argv[1:3]; w0 = float(sys.argv[3]) if len(sys.argv) > 3 else 5.2
res = {}
for pol in ("TE", "TM"):
    r = json.load(open(f"{base}_{pol}.json")); z = np.load(f"{base}_{pol}.npz")
    EK, HK = ("E", "H") if "E" in z.files else ("Ec", "Hc")      # SWG stations store the block-centre plane as Ec/Hc and the Bloch index as nB
    m = dict(E=z[EK].astype(complex), H=z[HK].astype(complex), y=z["y"], z=z["z"], pol=pol)
    neff = r["neff"] if "neff" in r else r["nB"]; z0 = r.get("z0", 0.0)
    for ng_name, ng in (("air", 1.0), ("matched", 1.444)):
        for psi0 in (0.0, 8.0):
            for axis, plane in (("y", True), ("z", False)):
                key = f"{pol}|{ng_name}|psi0={psi0:g}|{'inplane' if plane else 'vertical'}"
                dps = np.linspace(-10, 10, 81)
                cur = A.facet_curve(m, neff, w0, psi0 + dps, psi0_deg=psi0, n_g=ng, lam=1.55, axis=axis, z0=z0, tilt_in_plane=plane)
                ce = np.array([c["CE"] for c in cur]); ce0 = ce[len(ce) // 2]
                rel = 10 * np.log10(np.maximum(ce / ce0, 1e-9))
                def edge(sign):
                    idx = range(len(dps) // 2, len(dps)) if sign > 0 else range(len(dps) // 2, -1, -1)
                    prev = None
                    for i in idx:
                        if rel[i] < -1.0:
                            if prev is None: return 0.0
                            x0, y0, x1, y1 = dps[prev], rel[prev], dps[i], rel[i]
                            return float(abs(x0 + (-1.0 - y0) * (x1 - x0) / (y1 - y0)))
                        prev = i
                    return float("nan")
                slope = float((neff * np.cos(np.deg2rad(psi0)) - ng * np.cos(np.arcsin(neff * np.sin(np.deg2rad(psi0)) / ng))) )  # d(dq/k0)/d(psi) coefficient
                res[key] = dict(slope_coeff=slope, neff=neff, CE0=float(ce0), eta0=float(cur[len(cur) // 2]["eta"]), T0=float(cur[len(cur) // 2]["T"]),
                                half_window_1dB_pos=edge(+1), half_window_1dB_neg=edge(-1),
                                dpsi=[float(x) for x in dps], CE=[float(x) for x in ce], rel_dB=[float(x) for x in rel])
                print(key, "CE0=%.3f" % ce0, "1dB window  +%.2f / -%.2f deg" % (res[key]["half_window_1dB_pos"], res[key]["half_window_1dB_neg"]), flush=True)
                # (ii) fibre-tilt sensitivity with the facet fixed at psi0 (fibre angle error dphi about its optimum)
                k0 = 2 * np.pi / 1.55; psi0r = np.deg2rad(psi0); phi_opt = psi0r + A.beam_deviation(psi0r, neff, ng)
                dph = np.linspace(-4, 4, 33)
                etas = np.array([A.eta_tilt(m, w0, k0 * (neff * np.sin(psi0r) - ng * np.sin(phi_opt + np.deg2rad(d))), axis, ng, 1.55, 0.0, z0=z0) for d in dph])
                rel2 = 10 * np.log10(np.maximum(etas / etas[len(etas) // 2], 1e-9))
                def edge2(sign):
                    idx = range(len(dph) // 2, len(dph)) if sign > 0 else range(len(dph) // 2, -1, -1); prev = None
                    for i in idx:
                        if rel2[i] < -1.0:
                            if prev is None: return 0.0
                            return float(abs(dph[prev] + (-1.0 - rel2[prev]) * (dph[i] - dph[prev]) / (rel2[i] - rel2[prev])))
                        prev = i
                    return float("nan")
                res[key + "|FIBRETILT"] = dict(half_window_1dB_pos=edge2(+1), half_window_1dB_neg=edge2(-1), dphi=[float(x) for x in dph], rel_dB=[float(x) for x in rel2])
                print(key, "FIBRE tilt 1 dB window +%.2f / -%.2f deg" % (edge2(+1), edge2(-1)), flush=True)
json.dump(res, open(outj, "w"))
