import sys, numpy as np; sys.path.insert(0, "/home/user/work/code/phase5")
import fdms as F, geom as G
yn, zn = F.make_grid(sub=False, hf=0.01); g = F.Grid(yn, zn)
n1, E1, H1 = F.solve(g, G.bl(0.15, 0.81, 0), 8, sub=False, nguess=1.6, bc="000S")
O = np.einsum("kab,jab->kj", E1[..., 0] * g.dA, H1[..., 1]) - np.einsum("kab,jab->kj", E1[..., 1] * g.dA, H1[..., 0])
np.set_printoptions(precision=3, suppress=True, linewidth=200); print(np.round(n1, 4)); print(np.abs(O))
S = F.interface(E1, H1, E1, H1, g.dA); print("self T diag", np.abs(np.diag(S[2])))
