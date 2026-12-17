"""Analytic model of a weakly guiding sub-wavelength core (own derivation; validated against MPB in analysis scripts).

Scalar weak-guidance picture. A core of cross-section A = w*t whose permittivity exceeds the cladding by d_eps acts, for the
transverse field, as a 2-D point-like perturbation of strength  V = k0^2 * d_eps_eff * A.  Solving
    -(laplacian_t psi) - V*delta(r)*psi = -gamma^2 psi          (2-D, one bound state always exists)
with the core radius a = sqrt(A/pi) as the short-distance cut-off gives
    K0(gamma*a) = 2*pi / V   ->   gamma*a ~ 2*exp(-Euler)*exp(-2*pi/V),   n_eff^2 = n_clad^2 + gamma^2/k0^2 ,
and the field outside the core is psi(r) ~ K0(gamma*r).  The mode radius therefore grows EXPONENTIALLY as V -> 0: this is the
reason a mode expander lives close to cut-off and why its tolerance to the duty cycle / width is set by  d ln(gamma)/d ln(V) = 2*pi/V.

Polarisation: quasi-static depolarisation of a w x t rod (elliptic-cylinder factors N_y = t/(w+t), N_z = w/(w+t)); the field inside
the core for a transverse field along i is E_in = E_0 / (1 + N_i (eps_core/eps_clad - 1)), so
    d_eps_eff,i = (eps_core - eps_clad) / (1 + N_i (eps_core/eps_clad - 1)).
TE (E along y = width) uses N_y, TM (E along z = thickness) uses N_z.  N_y = N_z only for w = t: a SQUARE core is polarisation independent.
For an SWG core with transverse fields the Rytov parallel permittivity eps_par = f eps_Si + (1-f) eps_clad replaces eps_core.
"""
import numpy as np
from scipy.special import k0 as K0
from scipy.optimize import brentq

NSI, NOX = 3.476, 1.444
EULER = 0.5772156649

def depol(w, t):
    return t / (w + t), w / (w + t)            # (N_y, N_z)

def v_eff(w, t, pol, lam=1.55, eps_core=NSI ** 2, eps_clad=NOX ** 2):
    """effective perturbation strength V (units 1) for a w x t core (um)"""
    k0 = 2 * np.pi / lam; Ny, Nz = depol(w, t); N = Ny if pol == "TE" else Nz
    d = (eps_core - eps_clad) / (1 + N * (eps_core / eps_clad - 1))
    return k0 ** 2 * d * w * t

def gamma(V, a):
    """decay constant (1/um) from K0(gamma a) = 2 pi / V"""
    target = 2 * np.pi / V
    return brentq(lambda g: K0(g * a) - target, 1e-9, 50.0 / a)

def neff_from(w, t, pol, lam=1.55, eps_core=NSI ** 2, eps_clad=NOX ** 2, ca=1.0):
    k0 = 2 * np.pi / lam; a = ca * np.sqrt(w * t / np.pi)
    g = gamma(v_eff(w, t, pol, lam, eps_core, eps_clad), a)
    return float(np.sqrt(eps_clad + (g / k0) ** 2)), g

def eta_gauss(g, a, w0, n=4000):
    """overlap of the field psi = K0(g r) (r>a; constant K0(g a) inside) with a Gaussian of 1/e field radius w0 (scalar, circular)"""
    r = np.linspace(1e-4, 40 * max(w0, 1 / g), 200000); psi = np.where(r > a, K0(g * np.maximum(r, a)), K0(g * a)); G = np.exp(-(r / w0) ** 2)
    num = np.trapezoid(psi * G * r, r) ** 2; den = np.trapezoid(psi ** 2 * r, r) * np.trapezoid(G ** 2 * r, r)
    return float(num / den)
