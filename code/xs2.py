"""xs2.py - own extension of the JOB cross-section solver xs.py (xs.py itself is NOT modified).
Adds rectangles with their own thickness and vertical centre, so that bi-level (rib / slab + ridge) cross-sections can be solved
with the same semi-vectorial finite-difference machinery, EME code and absorbing boundaries as the validated JACKFRUIT chain.

rect tuple: (xc, width, n [, n_base [, thickness [, y_centre]]])   (SI units; thickness default = xs.h = 220 nm; y_centre default 0)
 - objects with xc > 0 have a mirror image at -xc (half-domain solver, even symmetry at x = 0), as in xs.py.
 - n_base = index replaced by n inside the rectangle (None -> cladding), for nested rectangles.
Validated against MPB (Phase 2 appendix) before use."""
import numpy as np
import xs
from xs import *   # noqa: F401,F403  (re-export h, sellmeier, axis, n_par ...)

class XS2(xs.XS):
    def eps(self, rects, substrate=True):
        e = np.full((self.nx, self.ny), self.nox ** 2, complex)
        if self.ttop is not None:
            fa = self._fr(self.ye, xs.h / 2 + self.ttop, 1)
            e += fa[None, :] * (1.0 - self.nox ** 2)
        if self.tbox is not None and substrate:
            fs = self._fr(self.ye, -1, -xs.h / 2 - self.tbox)
            nsub = 1.0 if substrate == "air" else self.nsi
            e += fs[None, :] * (nsub ** 2 - self.nox ** 2)
        for r in rects:
            xc, wd, n = r[:3]
            nbase = r[3] if (len(r) > 3 and r[3] is not None) else self.nox
            t = r[4] if len(r) > 4 else xs.h
            yc = r[5] if len(r) > 5 else 0.0
            fx = self._fr(self.xe, xc - wd / 2, xc + wd / 2)
            fy = self._fr(self.ye, yc - t / 2, yc + t / 2)
            e += np.outer(fx, fy) * (n ** 2 - nbase ** 2)
        return e + 1j * self.absorb
