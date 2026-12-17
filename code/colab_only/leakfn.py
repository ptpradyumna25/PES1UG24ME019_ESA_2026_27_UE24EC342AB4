"""tail-leakage estimate (same formula as leak_tail.py, wavelength as argument); 3 um BOX"""
import numpy as np
NSI, NOX = 3.476, 1.444
def leak(m, pol, n, lam, TBOX=3.0):
    k0 = 2 * np.pi / lam; zs = -(0.11 + TBOX)
    Ef, Hf = m["E"], m["H"]
    if Ef.ndim == 4: Ef, Hf = Ef[m["ic"]], Hf[m["ic"]]
    y, zz = m["y"], m["z"]; dy = y[1] - y[0]; dz = zz[1] - zz[0]; iz = int(np.argmin(abs(zz - zs)))
    g = k0 * np.sqrt(max(n * n - NOX ** 2, 1e-9)); kz = k0 * np.sqrt(NSI ** 2 - n ** 2)
    F = Ef if pol == "TE" else Hf; I = np.abs(F) ** 2
    tot = I.sum() * dy * dz; line = I[:, iz, 1].sum() * dy
    if pol == "TE": a = (kz / k0) / n * 4 / (1 + (kz / g) ** 2) * line / tot
    else: a = (kz / k0) * n / NSI ** 2 * 4 / (1 + ((kz / g) * (NOX ** 2 / NSI ** 2)) ** 2) * line / tot
    return float(4.343e3 * a)