"""Validate the leak_tail formula against the EXACT complex propagation constant of a 1-D leaky slab:
oxide (top, semi-inf) | Si core (t) | oxide spacer (d = BOX) | Si substrate (semi-inf).  TE and TM.  Transfer-matrix / impedance-recursion root solve for n_eff (complex)."""
import numpy as np
from scipy.optimize import fsolve, brentq
NSI, NOX = 3.476, 1.444; lam = 1.55; k0 = 2 * np.pi / lam
def kz(n, neff): return k0 * np.sqrt(complex(n * n - neff * neff))      # propagation const along z (Im>=0 chosen below)
def disp(neff, t, d, pol, sub=True):
    """admittance recursion from the bottom: returns residual of the characteristic equation (complex)."""
    def sq(n):
        q = np.sqrt(complex(neff ** 2 - n ** 2)) * k0      # decay constant (>0 real part for evanescent); for radiating sub: use outgoing
        return q
    # layers from bottom: substrate (outgoing, q_s = -i kz_s -> field exp(+ ... )). Use y(z) ratio u = (dF/dz)/F in each interface.
    qs = k0 * np.sqrt(complex(neff ** 2 - NSI ** 2)); qs = qs if sub else k0 * np.sqrt(complex(neff ** 2 - NOX ** 2))
    if sub and qs.real > 0: qs = -qs                      # outgoing wave: neff<NSI -> qs imaginary; choose Im part s.t. wave leaves (exp(-i|kz| z) downward)
    if sub: qs = -1j * abs(qs.imag) if qs.imag != 0 else qs
    qo = k0 * np.sqrt(complex(neff ** 2 - NOX ** 2)); qc = k0 * np.sqrt(complex(NSI ** 2 - neff ** 2))   # oxide decay, core wavenumber
    pe = 1.0 if pol == "TE" else None
    def eps(n): return n * n
    # log-derivative u = F'/F (z upward) at the top of each layer, TE: F=E_y continuous, F' continuous; TM: F=H_y, F'/eps continuous
    # substrate (z<0): F ~ exp(qs'*z) with qs' = decay going up-> u_sub = +qs_eff where F ~ exp(-i kz z) downward: u = -i kz... choose u_sub = -1j*kz_s*(-1) -> use u_sub = 1j*kz_s ... (sign fixed by Im(neff)>0 check below)
    ks = k0 * np.sqrt(complex(NSI ** 2 - neff ** 2))
    u = -1j * ks * (-1) if False else 1j * ks   # outgoing downward wave exp(-i ks z) has u = -i ks ... overwritten below
    u = -1j * ks                                  # F ~ exp(-i ks z): wave travelling to -z for time dependence exp(-i w t)? (e^{i(kx x - wt)}): downward flux needs F ~ exp(-i ks z)
    scale = (lambda n: 1.0) if pol == "TE" else (lambda n: 1.0 / (n * n))
    def through(u, n, thick, below_n):
        """propagate the log-derivative u (defined with F'/F, referenced as g = scale(n_below)*u) from the bottom of a layer of index n to its top"""
        g = scale(below_n) * u / scale(n)              # u inside the layer at its bottom
        kk = k0 * np.sqrt(complex(n * n - neff ** 2))
        # F = A cos(kk z) + B sin(kk z): F(0)=1, F'(0)=g -> F(th)=cos+ g/kk sin; F'(th)=-kk sin + g cos
        c, s = np.cos(kk * thick), np.sin(kk * thick)
        return (-kk * s + g * c) / (c + g / kk * s)
    n_below = NSI
    u1 = through(u, NOX, d, n_below)   # spacer (BOX)
    u2 = through(u1, NSI, t, NOX)      # core
    # top oxide semi-infinite: F ~ exp(-q (z - ztop)) -> u_top = -qo
    g_top = scale(NSI) * u2 / scale(NOX)
    return g_top + qo
def exact_neff(t, d, pol, guess):
    f = lambda x: [disp(x[0] + 1j * x[1], t, d, pol).real, disp(x[0] + 1j * x[1], t, d, pol).imag]
    sol = fsolve(f, [guess, 1e-6], xtol=1e-14)
    return sol[0] + 1j * sol[1]
def lossless_neff(t, pol):
    f = lambda n: (lambda qo, kc: (kc * np.tan(kc * t / 2) - qo) if True else 0)(0, 0)
    return None
def solve_lossless(t, pol):
    def F(n):
        qo = k0 * np.sqrt(n * n - NOX ** 2); kc = k0 * np.sqrt(NSI ** 2 - n * n)
        r = 1.0 if pol == "TE" else (NSI ** 2 / NOX ** 2)
        return np.tan(kc * t) - (2 * r * qo * kc) / (kc ** 2 - (r * qo) ** 2)     # symmetric slab, fundamental
    ns = np.linspace(NOX + 1e-4, NSI - 1e-4, 20000); v = np.array([F(n) for n in ns])
    for i in range(len(ns) - 1, 0, -1):
        if v[i] * v[i + 1 if i + 1 < len(ns) else i] < 0 and abs(v[i] - v[i - 1]) < 50: pass
    # robust: root of the phase condition  kc t = 2 atan(r qo/kc)
    g = lambda n: np.sqrt(NSI ** 2 - n * n) * k0 * t - 2 * np.arctan((1.0 if pol == "TE" else NSI ** 2 / NOX ** 2) * np.sqrt(n * n - NOX ** 2) / np.sqrt(NSI ** 2 - n * n))
    return brentq(g, NOX + 1e-9, NSI - 1e-9)
def tail_formula(t, d, pol, n):
    """leak_tail formula applied to the lossless slab field: |F(z_s)|^2 / int|F|^2 dz (1-D)"""
    qo = k0 * np.sqrt(n * n - NOX ** 2); kc = k0 * np.sqrt(NSI ** 2 - n * n); r = 1.0 if pol == "TE" else NSI ** 2 / NOX ** 2
    # symmetric slab: core |z|<t/2: F=cos(kc z); outside F=cos(kc t/2) exp(-qo(|z|-t/2))
    a = np.cos(kc * t / 2); zs = -(t / 2 + d)
    Fzs2 = (a * np.exp(-qo * d)) ** 2
    zz = np.linspace(-t / 2, t / 2, 4001); I = np.trapezoid(np.cos(kc * zz) ** 2, zz) + 2 * a * a / (2 * qo)
    gam = qo; kzs = k0 * np.sqrt(NSI ** 2 - n * n)
    if pol == "TE": al = (kzs / k0) / n * 4 / (1 + (kzs / gam) ** 2) * Fzs2 / I
    else:
        al = (kzs / k0) * n / NSI ** 2 * 4 / (1 + ((kzs / gam) * (NOX ** 2 / NSI ** 2)) ** 2) * Fzs2 / I   # (TM F=H_y: same field-normalisation form)
    return 4.343e3 * al
if __name__ == "__main__":
    print("t_nm pol neff  exact_dB/mm  formula_dB/mm  ratio")
    for pol in ("TE", "TM"):
        for t in (0.04, 0.06, 0.08, 0.10, 0.15):
            try:
                n0 = solve_lossless(t, pol); ne = exact_neff(t, 3.0, pol, n0 + 1e-6)
                ex = 4.343e3 * 2 * k0 * abs(ne.imag); fo = tail_formula(t, 3.0, pol, n0)
                print(int(t * 1000), pol, round(n0, 4), "%.4g" % ex, "%.4g" % fo, "%.2f" % (fo / ex if ex > 0 else np.nan))
            except Exception as e:
                print(int(t * 1000), pol, "ERR", repr(e)[:60])
