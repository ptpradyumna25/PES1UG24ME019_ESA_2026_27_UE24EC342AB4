"""ESA helpers (own code): full-vector MPB modes and a full-vector (Poynting) overlap with the SMF mode.

Geometry convention: propagation along x; cross-section plane = (y, z); y = lateral (width), z = vertical (thickness).
Cladding = SiO2 everywhere unless 'bg' given. Units: um.  MPB units: c = eps0 = mu0 = 1  (so Z = 1/n).
Coordinates of rects: dict(yc, zc, w, t, n) -> block centred at (yc, zc), width w (y), thickness t (z), index n
(or n = (n_par, n_perp) for an anisotropic effective-medium block: eps_xx = n_perp^2, eps_yy = eps_zz = n_par^2).

Overlap (symmetrised mode-matching coefficient, fibre = linearly polarised Gaussian with waist w0 = MFD/2 in glass n_f):
    eta = | 1/2 int (E_m x H_f* + E_f* x H_m) . x dA |^2 / ( P_m P_f ),   P = Re int (E x H*) . x dA
"""
import numpy as np, meep as mp
from meep import mpb
mp.verbosity(0)
NSI, NOX = 3.476, 1.444

def _mat(n):
    if isinstance(n, (tuple, list)):
        return mp.Medium(epsilon_diag=mp.Vector3(n[1] ** 2, n[0] ** 2, n[0] ** 2))
    return mp.Medium(index=n)

def _geom(rects):
    return [mp.Block(center=mp.Vector3(0, r["yc"], r["zc"]), size=mp.Vector3(mp.inf, r["w"], r["t"]), material=_mat(r["n"])) for r in rects]

def _parity(pol, zsym):
    # TE: E_y dominant (even in y as a function -> ODD_Y mirror parity); TM: E_z dominant -> EVEN_Y.  z-mirror only if structure symmetric in z
    if pol == "TE":
        return mp.ODD_Y + (mp.EVEN_Z if zsym else 0)
    return mp.EVEN_Y + (mp.ODD_Z if zsym else 0)

def solve2d(rects, pol, lam=1.55, cell=(14, 14), res=32, bg=NOX, nguess=None, zsym=True):
    """2D cross-section mode (uniform along x). returns dict(neff, E, H, y, z) with E,H arrays (ny, nz, 3)."""
    ms = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0, cell[0], cell[1])), geometry=_geom(rects),
                        default_material=mp.Medium(index=bg), resolution=res, num_bands=1)
    nmax = max(max(r["n"]) if isinstance(r["n"], (tuple, list)) else r["n"] for r in rects)
    k = ms.find_k(_parity(pol, zsym), 1 / lam, 1, 1, mp.Vector3(1), 1e-6, (nguess or (bg + 0.01)) / lam, bg / lam * 0.98, nmax / lam)
    E = np.squeeze(ms.get_efield(1, bloch_phase=False)); H = np.squeeze(ms.get_hfield(1, bloch_phase=False))
    ny, nz = E.shape[:2]
    y = (np.arange(ny) + 0.5) / ny * cell[0] - cell[0] / 2; z = (np.arange(nz) + 0.5) / nz * cell[1] - cell[1] / 2
    return dict(neff=float(k[0] * lam), E=E, H=H, y=y, z=z, pol=pol)

def solve3d_bloch(Lam, blocks3d, pol, lam=1.55, cell=(20, 20), res=(48, 20, 20), bg=NOX, nguess=None, nmax=None, zsym=True):
    """3D periodic structure (period Lam along x). blocks3d: list of dict(xc, yc, zc, lx, w, t, n). returns dict with fields (nx, ny, nz, 3)."""
    geom = [mp.Block(center=mp.Vector3(b.get("xc", 0), b["yc"], b["zc"]), size=mp.Vector3(b["lx"], b["w"], b["t"]), material=_mat(b["n"])) for b in blocks3d]
    ms = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(Lam, cell[0], cell[1])), geometry=geom, default_material=mp.Medium(index=bg),
                        resolution=mp.Vector3(*res), num_bands=1)
    nmax = nmax or NSI
    k = ms.find_k(_parity(pol, zsym), 1 / lam, 1, 1, mp.Vector3(1), 1e-5, (nguess or (bg + 0.01)) / lam, bg / lam * 0.98, nmax / lam)
    E = ms.get_efield(1, bloch_phase=False); H = ms.get_hfield(1, bloch_phase=False)
    nx, ny, nz = E.shape[:3]
    y = (np.arange(ny) + 0.5) / ny * cell[0] - cell[0] / 2; z = (np.arange(nz) + 0.5) / nz * cell[1] - cell[1] / 2
    return dict(nB=float(k[0] * lam), E=E, H=H, y=y, z=z, pol=pol, Lam=Lam, lam=lam)

def gaussian_fibre(y, z, pol, w0, nf=NOX, z0=0.0, y0=0.0):
    """E_f, H_f (ny,nz,3), polarisation along y (TE) or z (TM), propagating +x in glass nf (Z = 1/nf)."""
    Y, Z = np.meshgrid(y, z, indexing="ij"); G = np.exp(-((Y - y0) ** 2 + (Z - z0) ** 2) / w0 ** 2)
    E = np.zeros(G.shape + (3,)); H = np.zeros(G.shape + (3,))
    if pol == "TE":
        E[..., 1] = G; H[..., 2] = nf * G      # x_hat x y_hat = z_hat
    else:
        E[..., 2] = G; H[..., 1] = -nf * G     # x_hat x z_hat = -y_hat
    return E, H

def _cross_x(Ea, Hb):   # (Ea x Hb*) . x_hat  per pixel
    return Ea[..., 1] * np.conj(Hb[..., 2]) - Ea[..., 2] * np.conj(Hb[..., 1])

def overlap_poynting(Em, Hm, Ef, Hf):
    """full-vector symmetrised mode-matching efficiency (power fraction of the fibre mode that couples into the waveguide mode)"""
    c = 0.5 * np.sum(_cross_x(Em, Hf) + np.conj(_cross_x(Ef, Hm)))
    Pm = np.real(np.sum(_cross_x(Em, Hm))); Pf = np.real(np.sum(_cross_x(Ef, Hf)))
    return float(abs(c) ** 2 / (Pm * Pf))

def best_overlap(m, w0, zs=(0.0,), nf=NOX, plane=None):
    """overlap of mode dict m with the Gaussian fibre of waist w0, scanning the fibre height z0 over zs. plane = x-index for 3D fields"""
    E, H = m["E"], m["H"]
    if E.ndim == 4:
        if plane == "mean":
            E, H = E.mean(axis=0), H.mean(axis=0)
        else:
            E, H = E[plane], H[plane]
    best = (-1, None)
    for z0 in zs:
        Ef, Hf = gaussian_fibre(m["y"], m["z"], m["pol"], w0, nf, z0)
        v = overlap_poynting(E, H, Ef, Hf)
        if v > best[0]: best = (v, z0)
    return best

def te_frac(m):
    E = m["E"]
    if E.ndim == 4: E = E[0]
    I = np.abs(E) ** 2
    return float(I[..., 1].sum() / I.sum()), float(I[..., 2].sum() / I.sum())


def solve2d_modes(rects, pol, nbands=10, lam=1.55, cell=(20, 20), res=32, bg=NOX, nguess=None, zsym=False):
    """Fundamental mode by find_k (exact at 1/lam), then the first `nbands` eigenmodes of the same parity class at the FIXED wavevector
    k0 = k_fund (one run, fast).  Band 0 is the fundamental (omega = 1/lam to solver tolerance); bands 1.. are further guided and box ('radiation') modes
    at slightly different frequencies omega_j.  Approximation: they are used as modes at 1/lam with n_eff,j = k/omega_j (weak dispersion; label this in the report).
    returns dict(neff[nb], beta[nb] (rad/um), freqs, E[nb,ny,nz,3], H[nb,ny,nz,3], y, z)."""
    nmax = max(max(r["n"]) if isinstance(r["n"], (tuple, list)) else r["n"] for r in rects)
    ms = mpb.ModeSolver(geometry_lattice=mp.Lattice(size=mp.Vector3(0, cell[0], cell[1])), geometry=_geom(rects),
                        default_material=mp.Medium(index=bg), resolution=res, num_bands=nbands)
    ms.num_bands = 1
    k = ms.find_k(_parity(pol, zsym), 1 / lam, 1, 1, mp.Vector3(1), 1e-6, (nguess or (bg + 0.01)) / lam, bg / lam * 0.98, nmax / lam)
    k0 = float(k[0])
    ms.num_bands = nbands
    ms.k_points = [mp.Vector3(k0)]
    ms.tolerance = 1e-7
    ms.run_parity(_parity(pol, zsym), True)
    fr = np.array(ms.all_freqs[0])
    Es = [np.squeeze(ms.get_efield(b + 1, bloch_phase=False)).astype(np.complex64) for b in range(nbands)]
    Hs = [np.squeeze(ms.get_hfield(b + 1, bloch_phase=False)).astype(np.complex64) for b in range(nbands)]
    ny, nz = Es[0].shape[:2]
    y = (np.arange(ny) + 0.5) / ny * cell[0] - cell[0] / 2; z = (np.arange(nz) + 0.5) / nz * cell[1] - cell[1] / 2
    neff = k0 / fr
    return dict(neff=neff, beta=2 * np.pi * neff / lam, freqs=fr, E=np.array(Es), H=np.array(Hs), y=y, z=z, pol=pol)
