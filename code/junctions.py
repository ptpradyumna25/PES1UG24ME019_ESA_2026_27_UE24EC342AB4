"""Overlaps between consecutive stations of a path (same cell/res, same grid): T = |1/2 int (Ea x Hb* + Eb* x Ha).x|^2 / (Pa Pb).
usage: python junctions.py OUTDIR pathname [pathname ...] (paths are chained in the order given)   -> prints per pair: neff_a, neff_b, T, loss_dB, and the implied local mismatch."""
import sys, glob, json, numpy as np
sys.path.insert(0, "/content/code")
import esa_mpb as E
out = sys.argv[1]; names = sys.argv[2:]; name = "+".join(names)
for pol in ("TE", "TM"):
    fs = [f for n in names for f in sorted(glob.glob(f"{out}/{n}_??_{pol}.json"))]
    prev = None
    for f in fs:
        r = json.load(open(f))
        if "error" in r: print(pol, f, "ERROR", r["error"]); prev = None; continue
        z = np.load(f.replace(".json", ".npz")); Ec = z["E"].astype(complex); Hc = z["H"].astype(complex)
        if prev is not None:
            T = E.overlap_poynting(prev[1], prev[2], Ec, Hc)
            print(pol, name, prev[0]["path"], prev[0]["i"], "->", r["path"], r["i"], "w/tL/wr", (round(r["wl"], 3), r["tL"], r["wr"]), "neff %.4f -> %.4f" % (prev[0]["neff"], r["neff"]), "T=%.5f  loss=%.4f dB" % (T, -10 * np.log10(T)), flush=True)
        prev = (r, Ec, Hc)
