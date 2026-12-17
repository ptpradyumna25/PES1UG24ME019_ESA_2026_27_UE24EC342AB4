"""Task 3: 3-D Meep FDTD of the bi-level near-facet abrupt width steps (own code; same method as code/fdtd_steps.py: eigenmode source,
mode-resolved monitors, 1450-1650 nm pulse, oxide all round as in the report's FDTD; the 150 nm film is centred at z=0 so both mirror
symmetries apply). Exact report geometry: 150 nm thin level, widths 180 -> 200 (1 um, the optimiser's 'abrupt' segment) -> 220 nm.
CASE: steps (180 | 1 um of 200 | 220)   st180 / st220 (straight references, same cell and monitors, for normalisation)
usage: mpirun -np NP python fdtd_nearfacet.py CASE POL RES [Yh] [Zh] OUTDIR"""
import sys, os, json, time, numpy as np, meep as mp
mp.verbosity(0)
NSI, NOX = 3.476, 1.444; Si, Ox = mp.Medium(index=NSI), mp.Medium(index=NOX)
case, pol, res = sys.argv[1], sys.argv[2], float(sys.argv[3]); Yh, Zh = float(sys.argv[4]), float(sys.argv[5]); OUT = sys.argv[6]
os.makedirs(OUT, exist_ok=True); tag = f"{case}_{pol}_r{int(res)}_Y{Yh:g}_Z{Zh:g}"
LAMs = np.linspace(1.45, 1.65, 41); freqs = 1 / LAMs
fmin, fmax = freqs.min(), freqs.max(); fcen, df = 0.5 * (fmin + fmax), 1.3 * (fmax - fmin)
dpml, Lin, Lmid, Lout, t = 1.0, 3.0, 1.0, 3.0, 0.15
sx = 2 * dpml + Lin + Lmid + Lout; x0 = -sx / 2 + dpml; xa = x0 + Lin; xb = xa + Lmid
def blk(xl, xr, w): return mp.Block(center=mp.Vector3(0.5 * (xl + xr), 0, 0), size=mp.Vector3(xr - xl, w, t), material=Si)
L, R = -sx / 2 - 1, sx / 2 + 1
if case == "steps": geom = [blk(L, xa, 0.18), blk(xa, xb, 0.20), blk(xb, R, 0.22)]
elif case == "st180": geom = [blk(L, R, 0.18)]
elif case == "st220": geom = [blk(L, R, 0.22)]
elif case == "st200": geom = [blk(L, R, 0.20)]
sy, sz = 2 * (Yh + dpml), 2 * (Zh + dpml)
if pol == "TE": syms = [mp.Mirror(mp.Y, phase=-1), mp.Mirror(mp.Z, phase=+1)]; par = mp.ODD_Y + mp.EVEN_Z; comp = mp.Ey
else: syms = [mp.Mirror(mp.Y, phase=+1), mp.Mirror(mp.Z, phase=-1)]; par = mp.EVEN_Y + mp.ODD_Z; comp = mp.Ez
cell = mp.Vector3(sx, sy, sz); csz = mp.Vector3(0, sy - 2 * dpml, sz - 2 * dpml)
xsrc, xin, xout = x0 + 0.25, x0 + 0.75, sx / 2 - dpml - 0.5
t0 = time.time()
src = [mp.EigenModeSource(mp.GaussianSource(fcen, fwidth=df), center=mp.Vector3(xsrc), size=csz, eig_band=1, eig_parity=par, eig_match_freq=True, direction=mp.X)]
sim = mp.Simulation(cell_size=cell, geometry=geom, boundary_layers=[mp.PML(dpml)], default_material=Ox, resolution=res, symmetries=syms, sources=src, eps_averaging=True)
fin = sim.add_mode_monitor(freqs, mp.ModeRegion(center=mp.Vector3(xin), size=csz))
fout = sim.add_mode_monitor(freqs, mp.ModeRegion(center=mp.Vector3(xout), size=csz))
sim.run(until_after_sources=mp.stop_when_fields_decayed(20, comp, mp.Vector3(xout), 1e-5))
ci = sim.get_eigenmode_coefficients(fin, [1], eig_parity=par); co = sim.get_eigenmode_coefficients(fout, [1], eig_parity=par)
a_in = np.abs(ci.alpha[0, :, 0]) ** 2; r_in = np.abs(ci.alpha[0, :, 1]) ** 2; a_out = np.abs(co.alpha[0, :, 0]) ** 2
T = a_out / a_in; R_ = r_in / a_in
nin = [float(v.x / f) for v, f in zip(ci.kpoints, freqs)][20] if hasattr(ci, "kpoints") else None
d = dict(tag=tag, case=case, pol=pol, res=res, Yh=Yh, Zh=Zh, lam=LAMs.tolist(), T=T.tolist(), R=R_.tolist(), neff_in_1550=nin, sec=round(time.time() - t0, 1), np=mp.count_processors())
if mp.am_master():
    json.dump(d, open(f"{OUT}/{tag}.json", "w")); print("RESULT", tag, "T1550=%.4f (%.3f dB) R=%.4f n_in=%s sec=%.0f" % (T[20], -10 * np.log10(T[20]), R_[20], nin, time.time() - t0), flush=True)
