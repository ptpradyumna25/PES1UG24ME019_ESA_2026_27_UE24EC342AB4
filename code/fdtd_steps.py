"""3-D Meep FDTD check of the abrupt steps (own code, ESA 2026).  Same tool for both arms.
Cases (propagation +x, Si n=3.476, SiO2 n=1.444 all round; substrate NOT included -- over <= 15 um the estimated leakage of these
well-confined sections is < 0.01 dB, so the cell is cut to the oxide; stated in LOG/report):
  swgN  : 450x220 strip | N periods of SWG (Lambda=420 nm, W=450 nm, block 240 / gap 180 nm) | 450x220 strip
          T_pair(lam) = |a_out|^2 into the strip fundamental mode.  By reciprocity the single hand-off transmission is T_h = sqrt(<T_pair>)
          (<> = average over a band to wash out the Fabry-Perot ripple between the two interfaces); two N values check that the
          Bloch section itself is lossless.
  ronset: thin level 810x150 nm  ->  810x150 + ridge 180x70 nm on top (centred)          (single interface)
  slabend: 810x150 + ridge 450x70  ->  450x220 strip                                     (single interface)
Source: eigenmode source (band chosen by polarisation check), Gaussian pulse 1.45-1.65 um.  Output: eigenmode coefficients
(forward, backward) at input and output flux planes, for the band of the right polarisation family (Ey- or Ez-dominant, checked).
usage: mpirun -np NP python fdtd_steps.py CASE POL RES [N] OUTDIR
"""
import sys, os, json, time
import numpy as np
import meep as mp

NSI, NOX = 3.476, 1.444
Si, Ox = mp.Medium(index=NSI), mp.Medium(index=NOX)
case, pol, res = sys.argv[1], sys.argv[2], float(sys.argv[3])
N = int(sys.argv[4]); OUT = sys.argv[5]
WS = float(sys.argv[6]) if len(sys.argv) > 6 else 0.45   # SWG block width (um)
WT = float(sys.argv[7]) if len(sys.argv) > 7 else 0.45   # input/output solid strip width (um)
os.makedirs(OUT, exist_ok=True)
tag = f"{case}_N{N}_{pol}_r{int(res)}" + ("" if (WS == 0.45 and WT == 0.45) else f"_W{int(round(WS*1e3))}_s{int(round(WT*1e3))}")
LAMs = np.linspace(1.45, 1.65, 41)
fmin, fmax = 1 / LAMs[-1], 1 / LAMs[0]; fcen, df = 0.5 * (fmin + fmax), 1.3 * (fmax - fmin)
freqs = 1 / LAMs
dpml = 1.0; Lin = 3.0; Lout = 3.0
H = 0.22; z_si0 = -0.11
geom = []
if case == "swg":
    Lam, blk = 0.42, 0.24
    Lmid = N * Lam
    sx = 2 * dpml + Lin + Lmid + Lout
    x0 = -sx / 2 + dpml
    xa = x0 + Lin                      # start of SWG section
    xb = xa + Lmid                     # end of SWG section
    geom.append(mp.Block(center=mp.Vector3((x0 - dpml + xa) / 2, 0, 0), size=mp.Vector3(xa - x0 + dpml, WT, H), material=Si))
    for i in range(N):                 # block first then gap (180 nm); the last gap touches the output strip
        geom.append(mp.Block(center=mp.Vector3(xa + i * Lam + blk / 2, 0, 0), size=mp.Vector3(blk, WS, H), material=Si))
    geom.append(mp.Block(center=mp.Vector3((xb + sx / 2) / 2, 0, 0), size=mp.Vector3(sx / 2 - xb, WT, H), material=Si))
    sy, sz = 4.0 + 2 * dpml + 2 * float(os.environ.get("EXTRA", 0)), 3.0 + 2 * dpml + 2 * float(os.environ.get("EXTRA", 0))   # EXTRA (um per side): cell-size check
    zsym = True
    xin, xout = x0 + 0.5, xb + Lout - 0.5
else:
    sx = 2 * dpml + Lin + Lout
    x0 = -sx / 2 + dpml; xa = 0.0
    tl, hr = 0.15, H - 0.15
    zt = z_si0 + tl / 2; zr = z_si0 + tl + hr / 2
    if case == "ronset":
        geom.append(mp.Block(center=mp.Vector3(0, 0, zt), size=mp.Vector3(mp.inf, 0.81, tl), material=Si))
        geom.append(mp.Block(center=mp.Vector3(sx / 4, 0, zr), size=mp.Vector3(sx / 2, 0.18, hr), material=Si))
    elif case == "slabend":
        geom.append(mp.Block(center=mp.Vector3(-sx / 4, 0, zt), size=mp.Vector3(sx / 2, 0.81, tl), material=Si))
        geom.append(mp.Block(center=mp.Vector3(-sx / 4, 0, zr), size=mp.Vector3(sx / 2, 0.45, hr), material=Si))
        geom.append(mp.Block(center=mp.Vector3(sx / 4, 0, 0), size=mp.Vector3(sx / 2, 0.45, H), material=Si))
    elif case.startswith("st_"):   # straight references of the four bi-level guides, same cell and monitors (normalisation)
        g = case[3:]
        if g in ("thin810", "r180", "r450"):
            geom.append(mp.Block(center=mp.Vector3(0, 0, zt), size=mp.Vector3(mp.inf, 0.81, tl), material=Si))
            if g != "thin810":
                geom.append(mp.Block(center=mp.Vector3(0, 0, zr), size=mp.Vector3(mp.inf, 0.18 if g == "r180" else 0.45, hr), material=Si))
        elif g == "s450":
            geom.append(mp.Block(center=mp.Vector3(0, 0, 0), size=mp.Vector3(mp.inf, 0.45, H), material=Si))
        else:
            raise SystemExit("unknown straight guide " + g)
    sy, sz = 5.0 + 2 * dpml, 4.0 + 2 * dpml
    zsym = False
    xin, xout = x0 + 0.5, sx / 2 - dpml - 0.5

if pol == "TE":
    syms = [mp.Mirror(mp.Y, phase=-1)] + ([mp.Mirror(mp.Z, phase=+1)] if zsym else [])
    par = mp.ODD_Y + (mp.EVEN_Z if zsym else 0)
else:
    syms = [mp.Mirror(mp.Y, phase=+1)] + ([mp.Mirror(mp.Z, phase=-1)] if zsym else [])
    par = mp.EVEN_Y + (mp.ODD_Z if zsym else 0)

cell = mp.Vector3(sx, sy, sz)
xsrc = x0 + 0.25
csz = mp.Vector3(0, sy - 2 * dpml, sz - 2 * dpml)

def family(sim, x, band):
    """(Ey fraction, Ez fraction) of eigenmode `band` (parity class `par`) at plane x, centre frequency"""
    em = sim.get_eigenmode(fcen, mp.X, mp.Volume(center=mp.Vector3(x), size=csz), band, mp.Vector3(fcen * 1.6), parity=par, match_frequency=True)
    ys = np.linspace(-csz.y / 2, csz.y / 2, 81); zs = np.linspace(-csz.z / 2, csz.z / 2, 81)
    I = np.zeros(3)
    for yy in ys[::2]:
        for zz in zs[::2]:
            e = [em.amplitude(mp.Vector3(x, yy, zz), c) for c in (mp.Ex, mp.Ey, mp.Ez)]
            I += np.abs(np.array(e)) ** 2
    return float(I[1] / I.sum()), float(I[2] / I.sum()), float(em.k.x / fcen)

def pick_band(x):
    want = 1 if pol == "TE" else 2
    sim0 = mp.Simulation(cell_size=cell, geometry=geom, boundary_layers=[mp.PML(dpml)], default_material=Ox, resolution=res,
                         symmetries=syms, eps_averaging=True)
    sim0.init_sim()
    info = []
    for b in (1, 2, 3):
        try:
            fy, fz, ne = family(sim0, x, b)
        except Exception as ex:
            info.append((b, None)); continue
        info.append((b, (round(fy, 3), round(fz, 3), round(ne, 4))))
        frac = fy if pol == "TE" else fz
        if frac > 0.5:
            sim0.reset_meep(); return b, info
    sim0.reset_meep(); return None, info

t0 = time.time()
bin_, info_in = pick_band(xin)
bout, info_out = pick_band(xout)
if mp.am_master(): print("bands", tag, bin_, info_in, bout, info_out, flush=True)
if bin_ is None or bout is None:
    if mp.am_master(): json.dump(dict(tag=tag, error="no band of the right family", info_in=info_in, info_out=info_out), open(f"{OUT}/{tag}.json", "w"))
    sys.exit(0)

src = [mp.EigenModeSource(mp.GaussianSource(fcen, fwidth=df), center=mp.Vector3(xsrc), size=csz, eig_band=bin_, eig_parity=par,
                          eig_match_freq=True, direction=mp.X)]
sim = mp.Simulation(cell_size=cell, geometry=geom, boundary_layers=[mp.PML(dpml)], default_material=Ox, resolution=res,
                    symmetries=syms, sources=src, eps_averaging=True)
fin = sim.add_mode_monitor(freqs, mp.ModeRegion(center=mp.Vector3(xin), size=csz))
fout = sim.add_mode_monitor(freqs, mp.ModeRegion(center=mp.Vector3(xout), size=csz))
sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey if pol == "TE" else mp.Ez, mp.Vector3(xout), 1e-6))
ci = sim.get_eigenmode_coefficients(fin, [bin_], eig_parity=par)
co = sim.get_eigenmode_coefficients(fout, [bout], eig_parity=par)
a_in = np.abs(ci.alpha[0, :, 0]) ** 2; r_in = np.abs(ci.alpha[0, :, 1]) ** 2
a_out = np.abs(co.alpha[0, :, 0]) ** 2
T = a_out / a_in; R = r_in / a_in
res_d = dict(tag=tag, case=case, pol=pol, res=res, N=N, lam=LAMs.tolist(), T=T.tolist(), R=R.tolist(), band_in=bin_, band_out=bout,
             info_in=info_in, info_out=info_out, sec=round(time.time() - t0, 1), np=mp.count_processors(), cell=[sx, sy, sz])
if mp.am_master():
    json.dump(res_d, open(f"{OUT}/{tag}.json", "w"))
    i0 = int(np.argmin(abs(LAMs - 1.55)))
    print("RESULT", tag, "T1550=%.4f (%.3f dB) <T>=%.4f R1550=%.4f sec=%.0f" % (T[i0], -10 * np.log10(T[i0]), T.mean(), R[i0], time.time() - t0), flush=True)
