import sys, numpy as np; sys.path.insert(0, "/home/user/work/code/phase5")
import fdms as F, geom as G
yn, zn = F.make_grid(sub=False, hf=0.01, half=True); g = F.Grid(yn, zn)
for bc in ("000S", "000A", "00S0", "00A0"):
    try:
        neff, E, H = F.solve(g, G.bl(0.15, 0.18, 0), 4, sub=False, nguess=1.47, bc=bc)
        print(bc, [(round(n.real, 5), round(float(F.polfrac(E[i], g)), 2)) for i, n in enumerate(neff)], flush=True)
    except Exception as e: print(bc, e)
