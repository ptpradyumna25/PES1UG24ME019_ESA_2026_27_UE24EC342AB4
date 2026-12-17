"""Collect phase-5 outputs -> results/phase5_validation/summary.json + printed tables (own code)."""
import json, glob, os, numpy as np
R = "/home/user/work/results/phase5_validation"
db = lambda x: -10 * np.log10(x)
def rich(v):   # first-order-like sequence at h, h/2, h/4: geometric extrapolation
    d1, d2 = v[1] - v[0], v[2] - v[1]; r = d2 / d1
    return v[2] + d2 * r / (1 - r), r
t1 = [json.loads(l) for l in open(f"{R}/task1_facet/t1_final.jsonl")]
S = {"task1": {}, "eme": [], "notes": []}
for pol in ("TE", "TM"):
    for sub in (False, True):
        v = [next(d for d in t1 if d["pol"] == pol and d["sub"] == sub and d["hf"] == h and d["Y"] == 16 and d["zsub"] == 1.0 and d["smax"] == 1.0) for h in (0.005, 0.0025, 0.00125)]
        e, r = rich([x["eta"] for x in v]); n, _ = rich([x["neff"] for x in v])
        S["task1"][f"{pol}_{'sub' if sub else 'nosub'}"] = dict(eta_grid=[x["eta"] for x in v], eta_extrap=round(e, 4), ratio=round(r, 3), loss_dB_extrap=round(db(e), 3),
            neff_grid=[x["neff"] for x in v], neff_extrap=round(n, 5), leak_dB_mm=[x["leak_dB_mm"] for x in v], z0=[x["z0"] for x in v])
    alt = {f"{d['Y']}_{d['zsub']}_{d['smax']}_{d['sub']}": (d["eta"], d["leak_dB_mm"]) for d in t1 if d["pol"] == pol and d["hf"] == 0.0025}
    S["task1"][f"{pol}_window_absorber_checks_hf2.5nm"] = alt
for f in sorted(glob.glob(f"{R}/eme/device*.jsonl")) + [f"{R}/eme/steps.jsonl"]:
    for l in open(f):
        d = json.loads(l); d.pop("top_a", None); S["eme"].append(d)
json.dump(S, open(f"{R}/summary.json", "w"), indent=1)
for k, v in S["task1"].items():
    print(k, {a: b for a, b in v.items() if a in ("eta_grid", "eta_extrap", "loss_dB_extrap", "leak_dB_mm", "z0", "neff_extrap")} if "eta_grid" in v else v)
for d in S["eme"]:
    print(d["case"], d["pol"], d["hf"], d["nmodes"], d["ncell"], d["lam"], "taper %.3f dB" % d["loss_fund_dB"], "| full-expansion %.2f dB" % d["loss_device_dB"] if "loss_device_dB" in d else "")
