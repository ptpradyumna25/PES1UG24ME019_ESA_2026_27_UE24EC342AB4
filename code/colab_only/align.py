"""Fibre misalignment tolerance from the stored facet fields (own code).  eta(dy, dz) = full-vector overlap with the SMF Gaussian (w0 5.2 um)
displaced by dy (lateral) or dz (vertical, about the best height).  Prints eta(0) and the +-offsets at 1 dB and 3 dB excess loss."""
import sys, numpy as np, os
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "/content/code")
import esa_mpb as E
cases = [("SWG swgA_0", "/content/out/swg/swgA_0_%s.npz", "Ec", "Hc"), ("bilevel thin_t150_00", "/content/out/bilevel/thin_t150_00_%s.npz", "E", "H")]
off = np.arange(0, 6.01, 0.1)
def window(etas, e0, dB):
    lim = e0 * 10 ** (-dB / 10); idx = np.where(etas < lim)[0]
    if len(idx) == 0: return float("nan")
    i = idx[0]; return float(off[i - 1] + (off[i] - off[i - 1]) * (etas[i - 1] - lim) / (etas[i - 1] - etas[i]))
for name, pat, ek, hk in cases:
    for pol in ("TE", "TM"):
        z = np.load(pat % pol); Em, Hm = z[ek].astype(complex), z[hk].astype(complex); y, zz = z["y"], z["z"]
        best = max(((E.overlap_poynting(Em, Hm, *E.gaussian_fibre(y, zz, pol, 5.2, z0=z0)), z0) for z0 in np.arange(-0.5, 0.51, 0.05)))
        e0, z0 = best
        ey = np.array([E.overlap_poynting(Em, Hm, *E.gaussian_fibre(y, zz, pol, 5.2, z0=z0, y0=d)) for d in off])
        ezp = np.array([E.overlap_poynting(Em, Hm, *E.gaussian_fibre(y, zz, pol, 5.2, z0=z0 + d)) for d in off])
        ezm = np.array([E.overlap_poynting(Em, Hm, *E.gaussian_fibre(y, zz, pol, 5.2, z0=z0 - d)) for d in off])
        print(name, pol, "eta0 %.4f z0best %.2f" % (e0, z0), "| lateral 1dB +-%.2f 3dB +-%.2f um" % (window(ey, e0, 1), window(ey, e0, 3)),
              "| vertical up 1dB %.2f 3dB %.2f, down 1dB %.2f 3dB %.2f um" % (window(ezp, e0, 1), window(ezp, e0, 3), window(ezm, e0, 1), window(ezm, e0, 3)), flush=True)
        np.savez("/content/out/align_%s_%s.npz" % (name.split()[0], pol), off=off, ey=ey, ezp=ezp, ezm=ezm, e0=e0, z0=z0)