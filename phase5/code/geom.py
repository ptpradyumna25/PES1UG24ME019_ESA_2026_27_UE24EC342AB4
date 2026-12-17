"""Station geometry (copied from code/bilevel_stations.py and code/swg_stations.py; unchanged dimensions) and segment lengths
(results/phase3/taper_opt_p2_L1.json, 'both' optimum) used by phase 5."""
NSI, NOX = 3.476, 1.444
def bl(tL, wl, wr):
    r = [dict(yc=0, zc=-0.11 + tL / 2, w=wl, t=tL, n=NSI)]
    if wr and wr > 0 and tL < 0.22 - 1e-9:
        hr = 0.22 - tL; r.append(dict(yc=0, zc=-0.11 + tL + hr / 2, w=wr, t=hr, n=NSI))
    return r
def strip(w): return [dict(yc=0, zc=0, w=w, t=0.22, n=NSI)]
LAMBDA_SWG = 0.42
def rytov(f, lam, Lam=LAMBDA_SWG, n1=NSI, n2=NOX, order=2):
    """EMT index pair (n_par for fields parallel to the block faces, n_perp for the field along propagation) of the SWG core.
    Calculation shortcut only: the device is the >=180 nm block/gap grating."""
    e1, e2 = n1 ** 2, n2 ** 2
    ep = f * e1 + (1 - f) * e2; en = 1 / (f / e1 + (1 - f) / e2)
    if order == 2:
        a = (3.141592653589793 * Lam * f * (1 - f) / lam) ** 2 / 3
        ep, en = ep + a * (e1 - e2) ** 2, en + a * (1 / e1 - 1 / e2) ** 2 * en ** 3 * ep
    return ep ** 0.5, en ** 0.5
def swg(W, f, lam=1.55, order=2):
    return [dict(yc=0, zc=0, w=W, t=0.22, n=rytov(f, lam, order=order))]
# arms: list of station geometries and segment lengths between consecutive stations
BL_THIN = [(0.15, w / 1e3, 0.0) for w in (180, 200, 220, 250, 300, 350, 400, 450, 540, 650, 810)]
BL_THIN_L = [1.0, 1.0, 25.422204357221915, 17.645436941162192, 9.198675354953934, 5.272663050002107, 2.1552481278276736, 21.6750867799647, 15.029861308057638, 9.389363403964209]
BL_RIDGE = [(0.15, 0.81, wr / 1e3) for wr in (180, 220, 260, 300, 350, 400, 450)]
BL_RIDGE_L = [7.381324892816683, 5.644211099530064, 5.042650862334478, 3.0760581734881836, 1.7889795289455799, 2.59976512612204]
SWG_ST = [(0.220, 180 / 420), (0.220, 0.5), (0.220, 240 / 420), (0.260, 240 / 420), (0.300, 240 / 420)]
SWG_L = [1.0, 1.0, 66.24785858242764, 36.98007199922566]
STRIP_W = [0.2, 0.22, 0.25, 0.28, 0.3, 0.35, 0.4, 0.45]
STRIP_L = [39.61253486687519, 30.515961621326657, 17.81852320242503, 9.172591010437031, 10.353032383921574, 5.230660199770883, 2.494848489080713]

# MPB n_eff of the report's stations (Table 3), used ONLY as the eigen-solver shift (search centre), never in any result
NEFF_BL_THIN = {"TE": [1.4469, 1.4522, 1.4627, 1.4937, 1.5990, 1.7455, 1.8915, 2.0117, 2.1624, 2.2751, 2.3667], "TM": [1.4450, 1.4456, 1.4466, 1.4486, 1.4530, 1.4590, 1.4660, 1.4735, 1.4872, 1.5032, 1.5231]}
NEFF_BL_RIDGE = {"TE": [2.4426, 2.4689, 2.4937, 2.5226, 2.5517, 2.5801, 2.6056], "TM": [1.6259, 1.6484, 1.6691, 1.6915, 1.7168, 1.7440, 1.7719]}
NEFF_STRIP = {"TE": [1.4784, 1.5124, 1.5987, 1.7267, 1.8254, 2.0488, 2.2233, 2.3503], "TM": [1.4950, 1.5119, 1.5407, 1.5699, 1.5907, 1.6407, 1.6880, 1.7301]}
NEFF_SWG = {"TE": [1.4453, 1.4468, 1.4494, 1.4625, 1.4918], "TM": [1.4452, 1.4466, 1.4490, 1.4542, 1.4597]}
