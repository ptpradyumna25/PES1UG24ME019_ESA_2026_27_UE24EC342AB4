"""Overlaps between consecutive 3-D Bloch SWG stations (block-centre planes) and the hand-off to the 450x220 strip.
usage: python swg_junctions.py OUTDIR"""
import sys, json, os, numpy as np
sys.path.insert(0, "/content/code")
import esa_mpb as E
out = sys.argv[1]
def ovE(a, b):
    a = a.astype(complex); b = b.astype(complex)
    return float(abs(np.sum(a * np.conj(b))) ** 2 / (np.sum(abs(a) ** 2) * np.sum(abs(b) ** 2)))
def load(n, pol):
    f = f"{out}/{n}_{pol}"
    if not os.path.exists(f + ".json"): return None
    r = json.load(open(f + ".json"))
    if "error" in r: return None
    z = np.load(f + ".npz"); return r, z
for pol in ("TE", "TM"):
    prev = None
    for i in range(8):
        cur = load(f"swgA_{i}", pol)
        if cur is None: print(pol, "swgA", i, "missing/error"); prev = None; continue
        r, z = cur
        if prev is not None:
            T = E.overlap_poynting(prev[1]["Ec"].astype(complex), prev[1]["Hc"].astype(complex), z["Ec"].astype(complex), z["Hc"].astype(complex))
            print(pol, "swgA_%d -> swgA_%d  W %.2f f %.3f  nB %.4f -> %.4f  T=%.4f loss=%.3f dB | Eov=%.4f loss=%.3f dB" % (i - 1, i, r["W"], r["f"], prev[0]["nB"], r["nB"], T, -10 * np.log10(T), ovE(prev[1]["Ec"], z["Ec"]), -10 * np.log10(ovE(prev[1]["Ec"], z["Ec"]))), flush=True)
        prev = (r, z)
    st = load("strip450", pol)
    if prev is not None and st is not None:
        for tag in ("Ec", "Ee"):
            Hn = tag.replace("E", "H")
            T = E.overlap_poynting(prev[1][tag].astype(complex), prev[1][Hn].astype(complex), st[1]["Ec"].astype(complex), st[1]["Hc"].astype(complex))
            print(pol, "last SWG (%s plane) -> strip450  nB %.4f -> %.4f  T=%.4f loss=%.3f dB | Eov=%.4f loss=%.3f dB" % (tag, prev[0]["nB"], st[0]["nB"], T, -10 * np.log10(T), ovE(prev[1][tag], st[1]["Ec"]), -10 * np.log10(ovE(prev[1][tag], st[1]["Ec"]))), flush=True)
