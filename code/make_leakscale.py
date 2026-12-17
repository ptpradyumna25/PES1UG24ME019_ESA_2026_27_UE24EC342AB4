"""Wavelength scaling of the CONTINUOUS-TAPER leakage (own code, ESA 2026) -> results/phase4/leakscale.json for budget.py.
Method (LOG 16 Dec): for arm a and polarisation p, every taper station i carries the weight w_i = alpha_i(1550) * Lbar_i (its share of the
1550 nm taper leakage; Lbar_i = half the optimised lengths of the segments either side).  Each station borrows the wavelength ratio
r(lam) = alpha(lam)/alpha(1550) of the computed reference station closest to it in n_eff at 1550 nm.  scale(lam) = sum w_i r_i / sum w_i.
References (exact text): facet stations from sens_bl.txt / sens_swg.txt (+ the 1550 values); bi-level w250/350/500 from conv.txt (B);
SWG station swgA_2 (W220 block 240) from conv.txt (C).  Wavelengths without a computed reference value are interpolated linearly in lam."""
import os, re, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results")
src = open(os.path.join(HERE, "taper_opt.py"), encoding="utf8").read(); ns = {"np": np}
exec(src[src.index("NCL ="):src.index("def segs")], ns)
tap = json.load(open(f"{R}/phase3/taper_opt_p2_L1.json"))
LAMS = [1.45, 1.50, 1.55, 1.60, 1.65]

def parse(fn, pat):
    d = {}
    if not os.path.exists(fn): return d
    for line in open(fn):
        m = re.match(pat, line)
        if m: d[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return d

conv = parse(f"{R}/phase4/conv.txt", r"(\S+) n ([\d.]+) .*leak ([\deE.+-]+)")
sbl = parse(f"{R}/phase4/sens_bl.txt", r"(\S+) neff ([\d.]+) .*leak ([\deE.+-]+)")
ssw = parse(f"{R}/phase4/sens_swg.txt", r"(\S+) nB ([\d.]+) .*leak ([\deE.+-]+)")

def ref_curve(points):
    """points {lam: alpha}; returns ratio at LAMS (linear interpolation in lam)"""
    ls = sorted(points); a = np.array([points[l] for l in ls]); a0 = points[1.55]
    return np.interp(LAMS, ls, a / a0)

refs = {}
for pol in ("TE", "TM"):
    # bi-level facet (thin 180): sens_bl + 1550 value from taper_opt data
    pts = {1.55: ns["bl"][pol]["a"][0]}
    for k, (n, a) in sbl.items():
        m = re.match(rf"bl_lam([\d.]+)_{pol}$", k)
        if m: pts[float(m.group(1))] = a
    refs[("bl", pol, "facet")] = (ns["bl"][pol]["n"][0], ref_curve(pts))
    for w in (250, 350, 500):
        pts = {float(re.search(r"_l([\d.]+)_", k).group(1)): a for k, (n, a) in conv.items() if k.startswith(f"B_w{w}_") and k.endswith(pol)}
        n0 = [n for k, (n, a) in conv.items() if k == f"B_w{w}_l1.55_{pol}"]
        if len(pts) >= 2 and n0 and pts.get(1.55, 0) > 0: refs[("bl", pol, f"w{w}")] = (n0[0], ref_curve(pts))
    pts = {1.55: ns["sw"][pol]["a"][0]}
    for k, (n, a) in ssw.items():
        m = re.match(rf"swg_lam([\d.]+)_{pol}$", k)
        if m: pts[float(m.group(1))] = a
    refs[("swg", pol, "facet")] = (ns["sw"][pol]["n"][0], ref_curve(pts))
    pts = {float(re.search(r"_l([\d.]+)_", k).group(1)): a for k, (n, a) in conv.items() if k.startswith("C_st2_") and k.endswith(pol)}
    n0 = [n for k, (n, a) in conv.items() if k == f"C_st2_l1.55_{pol}"]
    if len(pts) >= 2 and n0: refs[("swg", pol, "st2")] = (n0[0], ref_curve(pts))

out = {}
for arm, key, tkey in (("bl", "bl", "bilevel_thin"), ("swg", "sw", "swg")):
    out[arm] = {}
    for pol in ("TE", "TM"):
        a = np.array(ns[key][pol]["a"]); n = np.array(ns[key][pol]["n"]); L = np.array(tap[tkey]["both"]["L"])
        Lbar = np.zeros(len(a)); Lbar[:-1] += L / 2; Lbar[1:] += L / 2
        w = a * Lbar
        cand = [(v[0], v[1], k[2]) for k, v in refs.items() if k[0] == arm and k[1] == pol]
        r = np.zeros(len(LAMS)); used = []
        for i in range(len(a)):
            j = int(np.argmin([abs(c[0] - n[i]) for c in cand])); r += w[i] * cand[j][1]; used.append(cand[j][2])
        s = r / w.sum()
        out[arm][pol] = [[l, float(x)] for l, x in zip(LAMS, s)]
        print(arm, pol, "refs used per station:", used, "| scale", [round(float(x), 3) for x in s])
json.dump(out, open(f"{R}/phase4/leakscale.json", "w"), indent=1)
