"""Assemble facet.json (same structure as the original JACKFRUIT facet.json) from the per-task files written by run_repro_pool.py.
Usage: python assemble_facet.py /content/repro
facet rows: [lam, pol, sub, n, eta, T_F, leak_dB_per_mm, c] ; leak rows: [lam, pol, f, n, leak_dB_per_mm, c]"""
import glob, json, os, sys
wd = sys.argv[1] if len(sys.argv) > 1 else "."
fac = [json.load(open(f)) for f in glob.glob(os.path.join(wd, "rows", "facet_*.json"))]
lk = []
for f in glob.glob(os.path.join(wd, "rows", "leak_*.json")): lk += json.load(open(f))
fac.sort(key=lambda r: (r[0], r[1], r[2])); lk.sort(key=lambda r: (r[0], r[1], r[2]))
json.dump({"facet": fac, "leak": lk}, open(os.path.join(wd, "facet.json"), "w"))
print(len(fac), "facet rows,", len(lk), "leak rows")
