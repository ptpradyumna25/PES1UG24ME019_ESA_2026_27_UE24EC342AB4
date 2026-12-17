"""Ridge-to-slab overlay tolerance of the two bi-level abrupt steps (own code, ESA 2026).  Uses the mode fields saved by
sens_stations.py 'ov' (MPB 2-D, cell 20 um, res 64): ridge onset = thin 810x150 -> 810 slab + 180 ridge shifted by dy;
slab end = 810 slab + 450 ridge shifted by dy -> 450x220 strip.  Step loss = -10log10(full-vector Poynting overlap).
The dy = 0 value is the MPB nominal; the report adds (loss(dy) - loss(0)) to the FDTD nominal.  usage: python ov_overlap.py DIR"""
import sys, numpy as np
sys.path.insert(0, "/content/code")
import esa_mpb as E
d = sys.argv[1]
ld = lambda n: np.load(f"{d}/{n}.npz")
for pol in ("TE", "TM"):
    thin, strip = ld(f"ov_thin810_{pol}"), ld(f"ov_strip450_{pol}")
    for dy in (0, 20, 40):
        r1, r4 = ld(f"ov_r180_dy{dy}_{pol}"), ld(f"ov_r450_dy{dy}_{pol}")
        t1 = E.overlap_poynting(thin["E"].astype(complex), thin["H"].astype(complex), r1["E"].astype(complex), r1["H"].astype(complex))
        t2 = E.overlap_poynting(r4["E"].astype(complex), r4["H"].astype(complex), strip["E"].astype(complex), strip["H"].astype(complex))
        print(f"OV {pol} dy={dy} nm ridge_onset T={t1:.5f} ({-10*np.log10(t1):.4f} dB)  slab_end T={t2:.5f} ({-10*np.log10(t2):.4f} dB)", flush=True)
