"""Loss budget, bandwidth and tolerance tables per arm (own code, ESA 2026; runs locally on the exact-text results).
Total loss (dB) = facet  -10log10(eta)                          [MPB, simulated]
                + continuous taper (mismatch + leakage)          [taper_opt.py, estimated; both-pol optimum, 2 dB/cm assumed background]
                + abrupt steps / hand-off                        [3-D FDTD, simulated]
                (+ Fresnel 2 x 0.146 = 0.29 dB in an air gap, incoherent; the headline is for an index-matched gap)
Wavelength dependence: facet eta(lam) recomputed (sens_*.txt); the taper LEAKAGE part is scaled by LEAKSCALE[arm][pol](lam), the mean
ratio alpha(lam)/alpha(1550) of mid-taper stations (conv_cell.py parts B/C) - NOT the facet station, whose very weak guidance makes its
leakage fall with lambda; until those exist it is held at 1550 (factor 1). The taper MISMATCH part is held at its 1550 value (assumption).
SWG hand-off: single-interface T_h(lam) = sqrt(T_pair(lam)), T_pair = mean of the N8 and N12 runs where both exist (Fabry-Perot averaging).
Bandwidth: (a) 1-dB band = where loss <= min loss + 1 dB; (b) band where loss <= 2 dB (absolute), reported separately.
usage: python budget.py"""
import json, re, os, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
FR = 2 * 10 * np.log10(1 / (1 - ((1.444 - 1) / (1.444 + 1)) ** 2))  # air gap: TWO glass/air faces (chip facet + fibre end), incoherent sum

def read_sens(fn):
    d = {}
    if not os.path.exists(fn): return d
    for line in open(fn):
        if line.startswith("#") or not line.strip(): continue
        m = re.match(r"(\S+) .*eta ([\d.]+) .*leak ([\deE.+-]+)", line)
        if m: d[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return d

def db(x): return -10 * np.log10(x)

sp = json.load(open(f"{R}/phase4/fdtd_spectra.json")); lam = np.array(sp["lam"]); runs = sp["runs"]
T = lambda k: np.array(runs[k]["T"]) if k in runs else None
def bl_steps(pol):
    """bi-level ridge onset and slab end (FDTD).  Single interfaces: divided by sqrt of straight runs of the guides on
    either side (same cell, same monitors) when those exist.  Returns (T_ronset, T_slabend, label)."""
    Tr, Ts = T(f"ronset_N0_{pol}_r30"), T(f"slabend_N0_{pol}_r30")
    refs = [T(f"st_{g}_N0_{pol}_r30") for g in ("thin810", "r180", "r450", "s450")]
    if all(r is not None for r in refs):
        return np.minimum(Tr / np.sqrt(refs[0] * refs[1]), 1.0), np.minimum(Ts / np.sqrt(refs[2] * refs[3]), 1.0), ", guide-normalised"
    return Tr, Ts, ""

def handoff_pair(pol):
    """pair transmission of the chosen hand-off: big-cell runs ('_big', EXTRA 1 um/side) if present, else the small cell;
    N8/N12 mean where both exist (Fabry-Perot ripple).  Returns (Tpair, label)."""
    for suf, lab in (("_big", "big cell"), ("", "SMALL CELL")):
        k8, k12 = f"swg_N8_{pol}_r30_W300_s200{suf}", f"swg_N12_{pol}_r30_W300_s200{suf}"
        if T(k8) is not None:
            Tp = T(k8) if T(k12) is None else 0.5 * (T(k8) + T(k12))
            k0 = f"swg_N0_{pol}_r30_W300_s200{suf}"          # straight-strip reference in the same cell (PML loss along the strip)
            if T(k0) is not None: Tp = Tp / T(k0); lab += ", strip-normalised"
            return np.minimum(Tp, 1.0), f"{lab}, N8" + ("" if T(k12) is None else "+N12")   # T>1 (<=1 %, normalisation error near 1.65 um) clipped to 1
    return None, "missing"
tap = json.load(open(f"{R}/phase3/taper_opt_p2_L1.json"))

def taper(arm, pol):
    v = tap[arm]["both"]; return v[f"{pol}_mis_dB"], v[f"{pol}_leak_dB"], v["Ltot"]

sbl = read_sens(f"{R}/phase4/sens_bl.txt"); ssw = read_sens(f"{R}/phase4/sens_swg.txt")
eta0 = {"bl": {"TE": (0.7473, 0.8219), "TM": (0.8834, 2.96)}, "swg": {"TE": (0.8832, 0.588), "TM": (0.8861, 3.26)}}   # (eta, leak dB/mm) at 1550 (exact text)

def facet_curve(arm, pol):
    pts = {1.55: eta0[arm][pol]}
    src = sbl if arm == "bl" else ssw
    for k, v in src.items():
        m = re.match(rf"{arm}_lam([\d.]+)_{pol}$", k)
        if m: pts[float(m.group(1))] = v
    ls = np.array(sorted(pts)); e = np.array([pts[x][0] for x in ls]); a = np.array([pts[x][1] for x in ls])
    return ls, e, a

LS_FILE = f"{R}/phase4/leakscale.json"      # {arm: {pol: [[lam, ratio], ...]}} from conv_cell.py B/C
LSD = json.load(open(LS_FILE)) if os.path.exists(LS_FILE) else {}
def leakscale(arm, pol, L):
    if arm not in LSD: return np.ones_like(L)
    pts = np.array(LSD[arm][pol]); return np.interp(L, pts[:, 0], pts[:, 1])
print("taper leakage scaling:", "from " + LS_FILE if LSD else "HELD at 1550 value (no leakscale.json yet)")
out = {}
for arm in ("swg", "bl"):
    for pol in ("TE", "TM"):
        ls, e, a = facet_curve(arm, pol)
        lo, hi = ls.min(), ls.max(); mask = (lam >= lo - 1e-9) & (lam <= hi + 1e-9); L = lam[mask]
        eta = np.interp(L, ls, e); al = np.interp(L, ls, a)
        if arm == "swg":
            mis, lk, Lt = taper("swg", pol); smis, slk, sLt = taper("swg_strip", pol)
            Tp, hl = handoff_pair(pol)
            steps = 0.5 * db(Tp[mask]); stepname = f"hand-off (FDTD, sqrt pair, {hl})"
            tap_db = mis + lk * leakscale(arm, pol, L) + smis + slk; Ltot = Lt + sLt
        else:
            mis, lk, Lt = taper("bilevel_thin", pol); rmis, rlk, rLt = taper("bilevel_ridge", pol)
            Tr, Ts, nl = bl_steps(pol); stepname = "ridge onset + slab end (FDTD" + nl + ")"
            steps = db(Tr[mask]) + db(Ts[mask])
            tap_db = mis + lk * leakscale(arm, pol, L) + rmis + rlk; Ltot = Lt + rLt
        tot = db(eta) + tap_db + steps
        i0 = int(np.argmin(abs(L - 1.55)))
        inb = L[tot <= tot.min() + 1.0]; in2 = L[tot <= 2.0]
        out[f"{arm}_{pol}"] = dict(lam=L.tolist(), total=tot.tolist(), facet=db(eta).tolist(), taper=np.broadcast_to(tap_db, L.shape).tolist(), steps=steps.tolist(), Ltot=Ltot)
        out[f"{arm}_{pol}"].update(bw1=[float(inb.min()), float(inb.max())] if len(inb) else None, bw2=[float(in2.min()), float(in2.max())] if len(in2) else None, lmin=float(L[np.argmin(tot)]), totmin=float(tot.min()))
        print(f"{arm:3s} {pol}: @1550 facet {db(eta)[i0]:.3f} + taper {np.broadcast_to(tap_db, L.shape)[i0]:.3f} + {stepname} {steps[i0]:.3f} = {tot[i0]:.3f} dB "
              f"(air +{FR:.3f}); L = {Ltot:.0f} um; min {tot.min():.3f} dB at {L[np.argmin(tot)]:.3f}; "
              f"1-dB band {inb.min() if len(inb) else float('nan'):.3f}-{inb.max() if len(inb) else float('nan'):.3f} um (computed range {lo:.2f}-{hi:.2f}); "
              f"loss<=2 dB: {(f'{in2.min():.3f}-{in2.max():.3f}' if len(in2) else 'none')}")
for arm in ("swg", "bl"):
    a, b = np.array(out[f"{arm}_TE"]["total"]), np.array(out[f"{arm}_TM"]["total"])
    if len(a) == len(b): print(f"{arm} PDL max over band {np.max(abs(a - b)):.3f} dB, at 1550 {abs(a - b)[np.argmin(abs(np.array(out[f'{arm}_TE']['lam']) - 1.55))]:.3f} dB")
json.dump(out, open(f"{R}/phase4/budget.json", "w"), indent=1)

# ---------------- numbers.tex: every number the report text quotes from these results (no hand copying) ----------------
def f2(x): return f"{x:.2f}"
M = {}
i0 = lambda k: int(np.argmin(abs(np.array(out[k]["lam"]) - 1.55)))
for arm, A in (("swg", "SWG"), ("bl", "BL")):
    for pol in ("TE", "TM"):
        M[f"eta{A}{pol}"] = f"{eta0[arm][pol][0]:.3f}"
        M[f"{arm}{pol}"] = f2(out[f"{arm}_{pol}"]["total"][i0(f"{arm}_{pol}")])
    M[f"{arm}PDL"] = f2(abs(out[f"{arm}_TE"]["total"][i0(f"{arm}_TE")] - out[f"{arm}_TM"]["total"][i0(f"{arm}_TM")]))
for pol in ("TE", "TM"):
    M[f"tapersSWG{pol}"] = f2(tap["swg"]["both"][f"{pol}_dB"] + tap["swg_strip"]["both"][f"{pol}_dB"]); M[f"taperSWG{pol}"] = f2(tap["swg"]["both"][f"{pol}_dB"]); M[f"taperBL{pol}"] = f2(tap["bilevel_thin"]["both"][f"{pol}_dB"])
    M[f"strip{pol}"] = f2(tap["swg_strip"]["both"][f"{pol}_dB"])
    Tp, _ = handoff_pair(pol); hb = 0.5 * db(Tp)
    M[f"handoff{pol}"] = f2(hb[np.argmin(abs(lam - 1.55))]); M[f"_hmax{pol}"] = hb.max()
    Tr, Ts, _ = bl_steps(pol)
    M[f"ronset{pol}"] = f2(db(Tr)[np.argmin(abs(lam - 1.55))])
    M[f"slabend{pol}"] = f2(db(Ts)[np.argmin(abs(lam - 1.55))])
M["diffTE"] = f2(float(M["blTE"]) - float(M["swgTE"])); M["diffTM"] = f2(float(M["blTM"]) - float(M["swgTM"]))
for arm, A in (("swg", "SWG"), ("bl", "BL")):
    for pol in ("TE", "TM"):
        o = out[f"{arm}_{pol}"]
        if o["bw1"]: M[f"bwOne{A}{pol}"] = f"{o['bw1'][0]*1e3:.0f}--{o['bw1'][1]*1e3:.0f}"
        M[f"bwTwo{A}{pol}"] = f"{o['bw2'][0]*1e3:.0f}--{o['bw2'][1]*1e3:.0f}" if o["bw2"] else "none"
        M[f"min{A}{pol}"] = f2(o["totmin"]); M[f"lmin{A}{pol}"] = f"{o['lmin']*1e3:.0f}"
M["handoffMax"] = f"{np.ceil(100 * max(M.pop('_hmaxTE'), M.pop('_hmaxTM'))) / 100:.2f}"
for b, name in ((2, "Two"), (4, "Four")):
    fb = f"{R}/phase3/taper_opt_p2_L1_box{b}.json"
    if os.path.exists(fb):
        tb = json.load(open(fb))
        for pol in ("TE", "TM"): M[f"box{name}{pol}"] = f2(tb["swg"]["both"][f"{pol}_dB"] + tb["swg_strip"]["both"][f"{pol}_dB"])
        M[f"box{name}L"] = f"{tb['swg']['both']['Ltot'] + tb['swg_strip']['both']['Ltot']:.0f}"
al = open(f"{R}/phase4/align.txt").read()
def a1(case, pol): return float(re.search(rf"{case} {pol} .*?lateral 1dB \+-([\d.]+)", al).group(1))
M["alignSWG"] = f"{min(a1('SWG swgA_0', 'TE'), a1('SWG swgA_0', 'TM')):.1f}"
M["alignBLTE"] = f"{a1('bilevel thin_t150_00', 'TE'):.1f}"; M["alignBLTM"] = f"{a1('bilevel thin_t150_00', 'TM'):.1f}"
ang = {}
for arm, fn in (("SWG", "angle_swg.log"), ("BL", "angle_bl.log")):
    for line in open(f"{R}/phase3/{fn}"):
        m = re.match(r"(TE|TM)\|air\|psi0=0\|inplane CE0=[\d.]+ 1dB window \+([\d.]+)", line)
        if m: ang[(arm, m.group(1))] = float(m.group(2))
M["angSWG"] = f"{min(ang[('SWG', 'TE')], ang[('SWG', 'TM')]):.1f}"; M["angBLTE"] = f"{ang[('BL', 'TE')]:.1f}"; M["angBLTM"] = f"{ang[('BL', 'TM')]:.1f}"
with open(os.path.join(R, "..", "report", "numbers.tex"), "w") as fh:
    fh.write("% generated by code/budget.py - do not edit by hand\n")
    for k, v in M.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("numbers.tex:", " ".join(f"{k}={v}" for k, v in M.items()))

# ---------------- tab_budget.tex (generated) ----------------
def row(lbl, a, b, c, d, note=""):
    return f"{lbl} & {a} & {b} & {c} & {d} \\\\\n"
g = lambda arm, pol, key: out[f"{arm}_{pol}"][key][i0(f"{arm}_{pol}")]
tb = ("\\begin{tabular}{@{}l l cc l cc@{}}\\toprule\n"
      " & \\multicolumn{3}{c}{SWG arm} & \\multicolumn{3}{c}{bi-level arm}\\\\\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n"
      "Term (dB) & section & TE & TM & section & TE & TM\\\\\\midrule\n")
tb += f"Facet overlap (MPB) & W220 SWG & {f2(g('swg','TE','facet'))} & {f2(g('swg','TM','facet'))} & 180$\\times$150 strip & {f2(g('bl','TE','facet'))} & {f2(g('bl','TM','facet'))}\\\\\n"
tb += f"Continuous taper (Eq.~\\ref{{eq:Lstar}}) & SWG, \\SI{{{tap['swg']['both']['Ltot']:.0f}}}{{\\micro m}} & {M['taperSWGTE']} & {M['taperSWGTM']} & thin level, \\SI{{{tap['bilevel_thin']['both']['Ltot']:.0f}}}{{\\micro m}} & {M['taperBLTE']} & {M['taperBLTM']}\\\\\n"
tb += f"Abrupt step (FDTD) & hand-off & {M['handoffTE']} & {M['handoffTM']} & ridge onset & {M['ronsetTE']} & {M['ronsetTM']}\\\\\n"
tb += f"Second taper & strip, \\SI{{{tap['swg_strip']['both']['Ltot']:.0f}}}{{\\micro m}} & {M['stripTE']} & {M['stripTM']} & ridge, \\SI{{{tap['bilevel_ridge']['both']['Ltot']:.0f}}}{{\\micro m}} & {f2(tap['bilevel_ridge']['both']['TE_dB'])} & {f2(tap['bilevel_ridge']['both']['TM_dB'])}\\\\\n"
tb += f"Abrupt step (FDTD) & -- & -- & -- & slab end & {M['slabendTE']} & {M['slabendTM']}\\\\\\midrule\n"
tb += f"\\textbf{{Total, gel}} & \\SI{{{out['swg_TE']['Ltot']:.0f}}}{{\\micro m}} & \\textbf{{{M['swgTE']}}} & \\textbf{{{M['swgTM']}}} & \\SI{{{out['bl_TE']['Ltot']:.0f}}}{{\\micro m}} & \\textbf{{{M['blTE']}}} & \\textbf{{{M['blTM']}}}\\\\\n"
tb += f"Total, air gap (+{FR:.2f}) & & {f2(float(M['swgTE'])+FR)} & {f2(float(M['swgTM'])+FR)} & & {f2(float(M['blTE'])+FR)} & {f2(float(M['blTM'])+FR)}\\\\\\bottomrule\n\\end{{tabular}}\n"
open(os.path.join(R, "..", "report", "tab_budget.tex"), "w").write("% generated by code/budget.py - do not edit by hand\n" + tb)
print("tab_budget.tex written")
