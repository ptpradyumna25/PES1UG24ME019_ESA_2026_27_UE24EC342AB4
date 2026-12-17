"""Phase-5 full-vector FD mode solver + EME (own code). Wraps the Fallahkhair-Li-Murphy vector FD operator of EMpy_gpu (build_matrix /
compute_other_fields) with our own eigensolver, a common non-uniform grid, fractional-fill permittivity, graded absorbing layers, a Si substrate
under the 3 um BOX, full-vector fibre overlap and a bidirectional mode-matching EME (unconjugated overlaps, Redheffer cascade).
Coordinates: y lateral, z vertical (z=0 at Si mid-height; Si film z in [-0.11, 0.11]; BOX bottom z=-3.11), propagation x. Units um."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np, scipy.sparse.linalg as sla
import numpy.testing as _nt
if not hasattr(_nt, "Tester"): _nt.Tester = type("T", (), {"test": None, "bench": None})  # old EMpy package init expects it; unused
from EMpy_gpu.modesolvers.FD import VFDModeSolver
NSI, NOX = 3.476, 1.444
LAM = 1.55

def _axis(fine_lo, fine_hi, hf, lo, hi, hmax, g=0.12):
    """nodes: uniform hf on [fine_lo, fine_hi] (on multiples of hf), growing spacing (h = hf + g*dist, <= hmax) outside, to [lo, hi]"""
    pts = list(np.arange(fine_lo, fine_hi + hf / 2, hf))
    x = pts[-1]
    while x < hi - 1e-9:
        h = min(hmax, hf + g * (x - fine_hi)); x = min(hi, x + h); pts.append(x)
    x = pts[0]; left = []
    while x > lo + 1e-9:
        h = min(hmax, hf + g * (fine_lo - x)); x = max(lo, x - h); left.append(x)
    return np.array(left[::-1] + pts)

def make_grid(Y=12.5, ztop=9.0, sub=True, hf=0.01, hmax=0.2, zsub=1.0, hsub=0.04, half=True):
    y = _axis(0.0 if half else -0.45, 0.45, hf, 0.0 if half else -Y, Y, hmax)
    zl = -3.11 - zsub if sub else -12.0
    zf = _axis(-0.2, 0.2, hf, -3.11 if sub else zl, ztop, hmax)
    if sub:
        zs = np.arange(-3.11 - hsub, zl - 1e-9, -hsub)[::-1]
        z = np.r_[zs, zf]
    else:
        z = zf
    return y, z

def frac_rect(yn, zn, r):
    """fraction of each cell (centres between nodes) covered by rect r"""
    fy = np.clip(np.minimum(yn[1:], r["yc"] + r["w"] / 2) - np.maximum(yn[:-1], r["yc"] - r["w"] / 2), 0, None) / np.diff(yn)
    fz = np.clip(np.minimum(zn[1:], r["zc"] + r["t"] / 2) - np.maximum(zn[:-1], r["zc"] - r["t"] / 2), 0, None) / np.diff(zn)
    return np.outer(fy, fz)

def eps_tensor(yn, zn, rects, sub=True, absorb=(1.5, 1.5, 0.7), smax=1.0):
    """returns (ny-1, nz-1, 5) [exx, exy, eyx, eyy, ezz] in solver axes (x_s = y lateral, y_s = z vertical, z_s = propagation).
    rect n: scalar or (n_par, n_perp) EMT pair (n_perp along propagation). Fractional fill (linear eps average)."""
    yc = 0.5 * (yn[1:] + yn[:-1]); zc = 0.5 * (zn[1:] + zn[:-1])
    e_t = np.full((len(yc), len(zc)), NOX ** 2, complex); e_p = e_t.copy()
    if sub:
        e_t[:, zc < -3.11] = NSI ** 2; e_p[:, zc < -3.11] = NSI ** 2
        f = frac_rect(yn, zn, dict(yc=0, zc=-3.11 - 50, w=1e3, t=100))
        e_t = NOX ** 2 + f * (NSI ** 2 - NOX ** 2); e_p = e_t.copy()
    # sub-pixel smoothing: arithmetic eps average, but harmonic (inverse-eps) average for the field component normal to a cut interface
    inv_t = 1 / e_t; inv_p = 1 / e_p; py = np.zeros(e_t.shape, bool); pz = np.zeros(e_t.shape, bool)
    for r in rects:
        f = frac_rect(yn, zn, r)
        fy = frac_rect(yn, zn, dict(r, t=1e3)); fz = frac_rect(yn, zn, dict(r, w=1e4))
        py |= (f > 0) & (fy > 1e-9) & (fy < 1 - 1e-9); pz |= (f > 0) & (fz > 1e-9) & (fz < 1 - 1e-9)
        nt, npp = (r["n"], r["n"]) if np.isscalar(r["n"]) else r["n"]
        e_t = e_t * (1 - f) + f * nt ** 2; e_p = e_p * (1 - f) + f * npp ** 2
        inv_t = inv_t * (1 - f) + f / nt ** 2; inv_p = inv_p * (1 - f) + f / npp ** 2
    exx = np.where(py, 1 / inv_t, e_t); eyy = np.where(pz & ~py, 1 / inv_t, e_t)
    # graded absorber (imaginary eps, quadratic) on lateral walls, top, and bottom
    Dy, Dt, Db = absorb
    s = np.zeros_like(e_t.real)
    dl = np.maximum(0, (yc - (yn[-1] - Dy)) / Dy); dr = np.maximum(0, ((yn[0] + Dy) - yc) / Dy) if yn[0] < -1 else 0 * yc
    s += (np.maximum(dl, dr) ** 2)[:, None]
    s += (np.maximum(0, (zc - (zn[-1] - Dt)) / Dt) ** 2)[None, :]
    s += (np.maximum(0, ((zn[0] + Db) - zc) / Db) ** 2)[None, :]
    a = 1 + 1j * smax * s
    z0 = np.zeros_like(e_t)
    return np.stack([exx * a, z0, z0, eyy * a, e_p * a], axis=2)

class Grid:
    def __init__(self, yn, zn):
        self.yn, self.zn = yn, zn
        self.yc = 0.5 * (yn[1:] + yn[:-1]); self.zc = 0.5 * (zn[1:] + zn[:-1])
        self.dA = np.outer(np.diff(yn), np.diff(zn))

def solve(grid, rects, nmodes, sub=True, nguess=None, lam=LAM, absorb=(1.5, 1.5, 0.7), smax=1.0, tol=1e-9, bc="0000"):
    """returns neff[N] (sorted by Re desc), E (N, ny-1, nz-1, 2) [Ey_lat, Ez_vert], H same, at cell centres; modes normalised so int (E x H).x dA = 1 (unconjugated)"""
    eps = eps_tensor(grid.yn, grid.zn, rects, sub, absorb, smax)
    s = VFDModeSolver(lam, grid.yn, grid.zn, lambda xc, yc: eps, bc)
    s.nx, s.ny = len(grid.yn), len(grid.zn)
    A = s.build_matrix()
    k = 2 * np.pi / lam
    if nguess is None:
        nguess = max((r["n"] if np.isscalar(r["n"]) else r["n"][0]) for r in rects) * 0.0 + 2.0
    w, v = sla.eigs(A, k=nmodes, sigma=(nguess * k) ** 2, which="LM", tol=tol)
    neff = np.sqrt(w) / k
    neff = np.where(neff.real < 0, -neff, neff)
    idx = np.argsort(-neff.real); neff = neff[idx]; v = v[:, idx]
    nn = s.nx * s.ny
    Hx = [v[:nn, i].reshape(s.nx, s.ny) for i in range(nmodes)]; Hy = [v[nn:, i].reshape(s.nx, s.ny) for i in range(nmodes)]
    Hz, Ex, Ey, Ez = s.compute_other_fields(neff, Hx, Hy)
    c = lambda F: 0.25 * (F[1:, 1:] + F[1:, :-1] + F[:-1, 1:] + F[:-1, :-1])
    E = np.array([np.stack([Ex[i], Ey[i]], -1) for i in range(nmodes)])
    H = np.array([np.stack([c(Hx[i]), c(Hy[i])], -1) for i in range(nmodes)])
    nrm = np.sum((E[..., 0] * H[..., 1] - E[..., 1] * H[..., 0]) * grid.dA, axis=(1, 2))
    pw = np.sum(np.abs(E[..., 0] * np.conj(H[..., 1])) + np.abs(E[..., 1] * np.conj(H[..., 0])), axis=(1, 2))   # (unweighted scale)
    pw = np.sum((np.abs(E[..., 0] * np.conj(H[..., 1])) + np.abs(E[..., 1] * np.conj(H[..., 0]))) * grid.dA, axis=(1, 2))
    keep = (np.abs(nrm) > 0.05 * pw) & (neff.real > 1.0) & (np.abs(neff.imag) < float(os.environ.get("IMAX", "0.05")))   # drop strongly evanescent / absorber-trapped modes (carry no power over um) and spurious near-self-orthogonal (absorber) modes, whose unit normalisation blows up
    neff, E, H, nrm = neff[keep], E[keep], H[keep], nrm[keep]
    sq = np.sqrt(nrm)
    E = E / sq[:, None, None, None]; H = H / sq[:, None, None, None]
    return neff, E, H

def polfrac(E, grid):
    I = np.abs(E) ** 2 * grid.dA[..., None]
    return I[..., 0].sum(axis=(-2, -1)) / I.sum(axis=(-3, -2, -1)) if E.ndim == 4 else I[..., 0].sum() / I.sum()

def fundamental(neff, E, grid, pol, nmin=NOX - 0.02):
    """highest-Re(neff) mode of the polarisation family (TE: >50% |E|^2 in lateral E) with small loss"""
    pf = np.array([polfrac(E[i], grid) for i in range(len(neff))])
    ok = (pf > 0.5) if pol == "TE" else (pf < 0.5)
    ok &= (neff.real > nmin) & (np.abs(neff.imag) < 1e-3)
    return int(np.flatnonzero(ok)[0]) if ok.any() else None

def fibre(grid, pol, w0=5.2, z0=0.0, nf=NOX):
    Y, Z = np.meshgrid(grid.yc, grid.zc, indexing="ij"); G = np.exp(-(Y ** 2 + (Z - z0) ** 2) / w0 ** 2)
    E = np.zeros(G.shape + (2,), complex); H = np.zeros_like(E)
    if pol == "TE": E[..., 0] = G; H[..., 1] = nf * G
    else: E[..., 1] = G; H[..., 0] = -nf * G
    return E, H

def cx(Ea, Hb, dA): return np.sum((Ea[..., 0] * Hb[..., 1] - Ea[..., 1] * Hb[..., 0]) * dA)

def overlap_power(Em, Hm, Ef, Hf, dA):
    """full-vector Poynting overlap (same form as phase-1-4 esa_mpb.overlap_poynting)"""
    c = 0.5 * (cx(Em, np.conj(Hf), dA) + np.conj(cx(Ef, np.conj(Hm), dA)))
    Pm = np.real(cx(Em, np.conj(Hm), dA)); Pf = np.real(cx(Ef, np.conj(Hf), dA))
    return float(abs(c) ** 2 / (Pm * Pf))

def best_fibre(grid, Em, Hm, pol, zs=np.round(np.arange(-1.0, 2.01, 0.1), 2)):
    best = (-1, 0)
    for z0 in zs:
        Ef, Hf = fibre(grid, pol, z0=z0); v = overlap_power(Em, Hm, Ef, Hf, grid.dA)
        if v > best[0]: best = (v, float(z0))
    return best

def fibre_coeffs(grid, E, H, pol, z0):
    """excitation of each (unconjugated-normalised) mode by the unit-power fibre Gaussian, reflectionless projection"""
    Ef, Hf = fibre(grid, pol, z0=z0); P = np.real(cx(Ef, np.conj(Hf), grid.dA)); Ef /= np.sqrt(P); Hf /= np.sqrt(P)
    return np.array([0.5 * (cx(Ef, H[j], grid.dA) + cx(E[j], Hf, grid.dA)) for j in range(len(E))])

def interface(EL, HL, ER, HR, dA):
    """S-matrix blocks of an abrupt junction L|R. A[k,j]=int e_Lk x h_Rj, B[k,j]=int e_Rj x h_Lk"""
    A = np.einsum("kab,jab->kj", EL[..., 0] * dA, HR[..., 1]) - np.einsum("kab,jab->kj", EL[..., 1] * dA, HR[..., 0])
    B = np.einsum("jab,kab->kj", ER[..., 0] * dA, HL[..., 1]) - np.einsum("jab,kab->kj", ER[..., 1] * dA, HL[..., 0])
    Mi = np.linalg.inv(A + B)
    T12 = 2 * Mi; R11 = (B - A) @ Mi
    # from the right: same with roles swapped
    A2 = B.T; B2 = A.T          # A2[j,k]=int e_Rj x h_Lk, B2[j,k]=int e_Lk x h_Rj
    Mi2 = np.linalg.inv(A2 + B2)
    T21 = 2 * Mi2; R22 = (B2 - A2) @ Mi2
    return [R11, T21, T12, R22]    # S = [[S11,S12],[S21,S22]] with S21 = T12 (left->right)

def prop(neff, l, lam=LAM):
    b = 2 * np.pi / lam * neff; b = np.where(b.imag < 0, np.conj(b), b)   # decaying branch
    return np.diag(np.exp(1j * b * l))

def star(S, T):
    """Redheffer star product of S (left) and T (right); blocks [S11, S12, S21, S22]"""
    S11, S12, S21, S22 = S; T11, T12, T21, T22 = T
    I = np.eye(S22.shape[0])
    M1 = np.linalg.inv(I - T11 @ S22); M2 = np.linalg.inv(I - S22 @ T11)
    return [S11 + S12 @ M1 @ T11 @ S21, S12 @ M1 @ T12, T21 @ M2 @ S21, T22 + T21 @ M2 @ S22 @ T12]

def propS(neff, l):
    P = prop(neff, l); Z = np.zeros_like(P); return [Z, P, P, Z]

def interface_T(EL, HL, ER, HR, dA):
    """forward transmission matrix of an abrupt junction, overlap (projection) form, reflection neglected:
    T[j,k] = 1/2 [ int e_Lk x h_Rj + int e_Rj x h_Lk ]  (unconjugated, unit-normalised modes). Power sent to modes not kept
    (radiation outside the truncated basis) is lost; it is not allowed to recouple."""
    A = np.einsum("kab,jab->kj", EL[..., 0] * dA, HR[..., 1]) - np.einsum("kab,jab->kj", EL[..., 1] * dA, HR[..., 0])
    B = np.einsum("jab,kab->kj", ER[..., 0] * dA, HL[..., 1]) - np.einsum("jab,kab->kj", ER[..., 1] * dA, HL[..., 0])
    return 0.5 * (A + B).T

def power_normalise(E, H, dA):
    """conjugated (power) normalisation Re int E x H* = 1"""
    P = np.real(np.sum((E[..., 0] * np.conj(H[..., 1]) - E[..., 1] * np.conj(H[..., 0])) * dA, axis=(1, 2)))
    s = 1 / np.sqrt(np.abs(P)); return E * s[:, None, None, None], H * s[:, None, None, None]

def interface_T_conj(EL, HL, ER, HR, dA):
    """projection junction in the conjugated (Poynting) form, as code/eme_mpb.py of phases 1-4:
    T[j,k] = 1/2 [ int e_Lk x h_Rj* + int e_Rj* x h_Lk ] for power-normalised modes; bounded, no blow-up from non-normal absorber modes"""
    A = np.einsum("kab,jab->kj", EL[..., 0] * dA, np.conj(HR[..., 1])) - np.einsum("kab,jab->kj", EL[..., 1] * dA, np.conj(HR[..., 0]))
    B = np.einsum("jab,kab->kj", np.conj(ER[..., 0]) * dA, HL[..., 1]) - np.einsum("jab,kab->kj", np.conj(ER[..., 1]) * dA, HL[..., 0])
    return 0.5 * (A + B).T
