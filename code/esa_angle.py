"""Facet-angle / fibre-tilt model (own derivation).  Pure numpy; takes a chip mode dict from esa_mpb (E,H on a y-z grid, y = width axis, z = vertical).

Physics
 * A facet whose normal is rotated by psi from the waveguide axis (x).  The chip mode has tangential phase  k0 n_eff sin(psi) * s  along the facet (s = tangential coordinate).
   In the gap medium (index n_g) tangential-phase conservation gives the emitted beam angle beta from the facet normal:  n_g sin(beta) = n_eff sin(psi).
   Relative to the waveguide axis the emitted beam therefore deviates by  delta = beta - psi = asin(n_eff sin(psi)/n_g) - psi  (~ (n_eff/n_g - 1) psi).
 * A fibre whose axis makes an angle phi_f with the facet normal (in the gap) carries tangential phase k0 n_g sin(phi_f) * s.
   Phase mismatch at the facet:   dq = k0 (n_eff sin(psi) - n_g sin(phi_f)).
 * Coupling efficiency (power) of the full-vector mode with a Gaussian beam carrying this phase ramp (+ optional gap propagation d, Gaussian-beam spreading and curvature):
   eta = |1/2 int (E_m x H_f* + E_f* x H_m) . x|^2 / (P_m P_f)   evaluated numerically with E_f = G exp(i dq s) (symmetrised mode-matching, same as esa_mpb.overlap_poynting)
 * Interface power transmission at oblique incidence (Fresnel, n1 = n_eff -> n2 = n_g, angle psi): TE = s-polarised, TM = p-polarised (E in the incidence plane when the tilt is in-plane).
   For an out-of-plane (vertical) tilt the roles of s and p swap for the two polarisations.
 * Facet-angle tolerance is reported for a fibre aligned to the NOMINAL design (psi0, phi_f = psi0 + delta(psi0)); the error dpsi then changes delta by (d delta/d psi) dpsi.
Limits checked in selftest(): psi = 0 gives dq = 0 (eta = eta0); n_g = n_eff gives delta = 0 for every psi; Gaussian-Gaussian closed form eta = eta0 exp(-dq^2 / (2 (1/w1^2 + 1/w2^2)))."""
import numpy as np

def _cross_x(Ea, Hb):
    return Ea[..., 1] * np.conj(Hb[..., 2]) - Ea[..., 2] * np.conj(Hb[..., 1])

def beam_deviation(psi, n_eff, n_g):
    """angle (rad) by which the emitted beam deviates from the waveguide axis for a facet tilted by psi (rad)"""
    return np.arcsin(np.clip(n_eff * np.sin(psi) / n_g, -1, 1)) - psi

def fresnel_T(psi, n1, n2, pol):
    """power transmission at angle of incidence psi (from medium n1), pol 's' or 'p'"""
    st = n1 * np.sin(psi) / n2
    if abs(st) >= 1: return 0.0
    ci, ct = np.cos(psi), np.sqrt(1 - st ** 2)
    if pol == "s": r = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    else: r = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    return float(1 - r ** 2)

def gaussian_beam(y, z, pol, w0, n_g, lam, dq, axis="y", d=0.0, y0=0.0, z0=0.0, n_h=1.444):
    """Gaussian beam (waist w0 at the fibre end face) after a gap d (um) in medium n_g, with tangential phase ramp dq (rad/um) along `axis`."""
    k = 2 * np.pi * n_g / lam
    zR = k * w0 ** 2 / 2
    w = w0 * np.sqrt(1 + (d / zR) ** 2); invR = d / (d ** 2 + zR ** 2) if d != 0 else 0.0
    Y, Z = np.meshgrid(y, z, indexing="ij"); r2 = (Y - y0) ** 2 + (Z - z0) ** 2
    G = (w0 / w) * np.exp(-r2 / w ** 2) * np.exp(1j * k * r2 * invR / 2) * np.exp(1j * dq * (Y if axis == "y" else Z))
    E = np.zeros(G.shape + (3,), complex); H = np.zeros(G.shape + (3,), complex)
    if pol == "TE": E[..., 1] = G; H[..., 2] = n_h * G
    else: E[..., 2] = G; H[..., 1] = -n_h * G
    return E, H

def eta_tilt(m, w0, dq, axis="y", n_g=1.444, lam=1.55, d=0.0, z0=0.0, y0=0.0, plane=None, n_h=1.444):
    """power coupling of chip mode m (dict from esa_mpb) to the Gaussian beam with phase mismatch dq (rad/um)"""
    E, H = m["E"], m["H"]
    if E.ndim == 4: E, H = (E.mean(axis=0), H.mean(axis=0)) if plane == "mean" else (E[plane], H[plane])
    Ef, Hf = gaussian_beam(m["y"], m["z"], m["pol"], w0, n_g, lam, dq, axis, d, y0, z0, n_h)  # H impedance = chip-side index n_h (field AFTER the interface); interface loss is T_fresnel, applied separately
    c = 0.5 * np.sum(_cross_x(E, Hf) + np.conj(_cross_x(Ef, H)))
    Pm = np.real(np.sum(_cross_x(E, H))); Pf = np.real(np.sum(_cross_x(Ef, Hf)))
    return float(abs(c) ** 2 / (Pm * Pf))

def facet_curve(m, n_eff, w0, psis_deg, psi0_deg=0.0, n_g=1.0, lam=1.55, d=0.0, axis="y", plane=None, z0=0.0, tilt_in_plane=True):
    """efficiency vs facet angle psi for a fibre aligned to the nominal facet psi0.  returns list of dict(psi, delta_deg, eta_mode, T_fresnel, CE)"""
    k0 = 2 * np.pi / lam; out = []
    psi0 = np.deg2rad(psi0_deg); phi_f = psi0 + beam_deviation(psi0, n_eff, n_g)  # fibre angle to the facet normal that is optimal at psi0 (in the gap)
    for pdeg in psis_deg:
        psi = np.deg2rad(pdeg)
        # the fibre is fixed in space: its angle to the NEW facet normal is phi_f + (psi - psi0)  (facet normal rotated by psi - psi0; derivation in LOG.md; the earlier version had the opposite sign)
        phi = phi_f + (psi - psi0)
        dq = k0 * (n_eff * np.sin(psi) - n_g * np.sin(phi))
        eta = eta_tilt(m, w0, dq, axis, n_g, lam, d, z0=z0, plane=plane)
        pol_f = ("s" if m["pol"] == "TE" else "p") if tilt_in_plane else ("p" if m["pol"] == "TE" else "s")
        T = fresnel_T(psi, n_eff, n_g, pol_f)
        out.append(dict(psi_deg=float(pdeg), delta_deg=float(np.rad2deg(beam_deviation(psi, n_eff, n_g))), dq=float(dq), eta=eta, T=T, CE=eta * T))
    return out

def selftest():
    y = np.linspace(-20, 20, 401); z = np.linspace(-20, 20, 401); w1 = 5.2
    Y, Z = np.meshgrid(y, z, indexing="ij"); G = np.exp(-(Y ** 2 + Z ** 2) / w1 ** 2)
    nm = 1.444
    E = np.zeros(G.shape + (3,)); H = np.zeros(G.shape + (3,)); E[..., 1] = G; H[..., 2] = nm * G
    m = dict(E=E, H=H, y=y, z=z, pol="TE")
    eta0 = eta_tilt(m, w1, 0.0, n_g=nm); res = {"eta0_identical_gaussians (expect 1.0)": eta0}
    k0 = 2 * np.pi / 1.55
    for ang in (1.0, 2.0, 2.6):
        dq = k0 * np.sin(np.deg2rad(ang)); num = eta_tilt(m, w1, dq, n_g=1.0)
        closed = np.exp(-dq ** 2 / (2 * (2 / w1 ** 2)))
        res[f"tilt {ang} deg in air: numeric / closed form"] = (num, closed)
    res["1 dB angle in air (deg, closed form, w1=w2=5.2)"] = float(np.rad2deg(np.arcsin(np.sqrt(0.4605 * 2 / w1 ** 2) / k0)))
    res["delta(psi=8 deg, n_eff 1.445, n_g 1) deg (expect ~3.6)"] = float(np.rad2deg(beam_deviation(np.deg2rad(8), 1.445, 1.0)))
    res["delta with n_g = n_eff (expect 0)"] = float(beam_deviation(np.deg2rad(8), 1.445, 1.445))
    res["facet_curve psi=0 -> eta0 (expect 1)"] = facet_curve(m, 1.444, w1, [0.0], n_g=1.0)[0]["eta"]
    # limiting case: matched index (n_g = n_eff) -> the beam does not bend, tangential phases cancel for ANY facet angle with the fibre fixed -> eta must not change
    mm = dict(E=E, H=H, y=y, z=z, pol="TE")
    cur = facet_curve(mm, nm, w1, [0.0, 3.0, 8.0, 12.0], psi0_deg=8.0, n_g=nm)
    res["matched n_g=n_eff: eta at psi=0,3,8,12 with fibre fixed (expect equal)"] = [c["eta"] for c in cur]
    # closed-form window ratio: facet-angle window / fibre-tilt window = n_g cos(beta0) / (n_eff cos(psi0) - n_g cos(beta0))
    ne, ng = 1.45, 1.0
    for p0 in (0.0, 8.0):
        b0 = np.arcsin(ne * np.sin(np.deg2rad(p0)) / ng)
        res[f"closed-form ratio air psi0={p0}"] = ng * np.cos(b0) / (ne * np.cos(np.deg2rad(p0)) - ng * np.cos(b0))
        cf = facet_curve(mm, ne, w1, np.linspace(p0 - 6, p0 + 6, 241), psi0_deg=p0, n_g=ng)
        ce = np.array([c["eta"] for c in cf]); rel = 10 * np.log10(ce / ce.max()); ps = np.array([c["psi_deg"] for c in cf]) - p0
        k = np.where(rel[ps >= 0] < -1.0)[0]; win_fac = ps[ps >= 0][k[0]] if len(k) else float("nan")
        cl = facet_curve(mm, ne, w1, [p0], psi0_deg=p0, n_g=ng)  # placeholder to keep API usage
        k0 = 2 * np.pi / 1.55; dphi = np.linspace(0, 8, 801)
        etas = np.array([eta_tilt(mm, w1, k0 * (ne * np.sin(np.deg2rad(p0)) - ng * np.sin(b0 + np.deg2rad(d))), "y", ng, 1.55, 0.0) for d in dphi])
        rel2 = 10 * np.log10(etas / etas[0]); kk = np.where(rel2 < -1.0)[0]; win_fib = dphi[kk[0]] if len(kk) else float("nan")
        res[f"numeric ratio air psi0={p0} (facet window / fibre window)"] = win_fac / win_fib
    return res

if __name__ == "__main__":
    for k, v in selftest().items(): print(k, v)
