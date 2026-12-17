"""SWG facet station (W=220 nm, block 180 / gap 240 nm, period 420 nm: the report's exact facet grating, no shortcut) as a LEAKY Bloch mode,
3-D Meep FDTD (own code). One period, Bloch-periodic along x at fixed k = n_B/lambda (n_B from the report's MPB facet station);
PML on the y and z walls; optional Si substrate under the 3 um BOX (extends into the bottom PML). Harminv gives the complex
frequency (mode index k/f_r, temporal decay); a snapshot of the remaining field (after the pulse, other components gone into the PML)
gives the Bloch-mode E,H on the block-centre plane, overlapped with the SMF Gaussian (w0 = 5.2 um, Poynting form as in code/esa_mpb.py, fibre height scanned).
Spatial power loss alpha = 4*pi*|f_i| / v_g, v_g from a second k point (k*(1+dk)).
usage: python swg_leaky.py POL RES sub|nosub [kfac] [Ysemi] [ztop]"""
import sys, json, time, numpy as np, meep as mp
mp.verbosity(0)
NSI, NOX = 3.476, 1.444
pol, res, sub = sys.argv[1], float(sys.argv[2]), sys.argv[3] == "sub"
kfac = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
Ys = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0
ztop = float(sys.argv[6]) if len(sys.argv) > 6 else 8.0
LAM, Lam, f, W, H = 1.55, 0.42, 180 / 420, 0.22, 0.22
nB0 = {"TE": 1.4453, "TM": 1.4452}[pol]          # report Table 3 (MPB, unbounded oxide)
dpml, zsubt = 1.0, 0.6
zbot = -3.11 - zsubt if sub else -ztop   # unbounded check: oxide symmetric about the core, PML far from the mode
sy = 2 * (Ys + dpml); sz = (ztop + dpml) - (zbot - dpml); zc = 0.5 * ((ztop + dpml) + (zbot - dpml))
cell = mp.Vector3(Lam, sy, sz)
geom = [mp.Block(center=mp.Vector3(0, 0, 0 - zc), size=mp.Vector3(f * Lam, W, H), material=mp.Medium(index=NSI))]
if sub:
    zt = -3.11; zb = zbot - dpml - 1
    geom.insert(0, mp.Block(center=mp.Vector3(0, 0, 0.5 * (zt + zb) - zc), size=mp.Vector3(mp.inf, mp.inf, zt - zb), material=mp.Medium(index=NSI)))
k = mp.Vector3(kfac * nB0 / LAM)
fcen = 1 / LAM; df = 0.08 * fcen
comp = mp.Ey if pol == "TE" else mp.Ez
sym = [mp.Mirror(mp.Y, phase=-1 if pol == "TE" else +1)]
src = [mp.Source(mp.GaussianSource(fcen, fwidth=df), component=comp, center=mp.Vector3(0.0, 0, 0.02 - zc))]
sim = mp.Simulation(cell_size=cell, geometry=geom, sources=src, boundary_layers=[mp.PML(dpml, direction=mp.Y), mp.PML(dpml, direction=mp.Z)],
                    default_material=mp.Medium(index=NOX), resolution=res, k_point=k, symmetries=sym, eps_averaging=True)
t0 = time.time()
hv = mp.Harminv(comp, mp.Vector3(0.05, 0.0, 0.3 - zc), fcen, df)
T = float(sys.argv[7]) if len(sys.argv) > 7 else 600
sim.init_sim(); t_init = time.time() - t0
sim.run(mp.after_sources(hv), until_after_sources=T)
modes = [dict(f=m.freq, fi=m.decay, Q=m.Q, amp=abs(m.amp), err=m.err) for m in hv.modes]
out = dict(pol=pol, res=res, sub=sub, kfac=kfac, Ys=Ys, ztop=ztop, T=T, k=k.x, modes=modes)
if modes:
    m = max(modes, key=lambda d: d["amp"])
    out.update(f_r=m["f"], f_i=m["fi"], Q=m["Q"], nB=k.x / m["f"], lam_res=1 / m["f"])
    if kfac == 1.0:
        vol = mp.Volume(center=mp.Vector3(0, 0, 0), size=mp.Vector3(0, 2 * Ys, ztop - zbot))
        vol = mp.Volume(center=mp.Vector3(0, 0, 0.5 * (ztop + zbot) - zc), size=mp.Vector3(0, 2 * Ys, ztop - zbot))
        F = {c: sim.get_array(component=getattr(mp, c), vol=vol) for c in ("Ey", "Ez", "Hy", "Hz")}
        y = np.linspace(-Ys, Ys, F["Ey"].shape[0]); z = np.linspace(zbot, ztop, F["Ey"].shape[1])
        Y, Z = np.meshgrid(y, z, indexing="ij")
        Em = np.stack([F["Ey"], F["Ez"]], -1); Hm = np.stack([F["Hy"], F["Hz"]], -1)
        cx = lambda Ea, Hb: np.sum(Ea[..., 0] * np.conj(Hb[..., 1]) - Ea[..., 1] * np.conj(Hb[..., 0]))
        best = (-1, 0)
        for z0 in np.round(np.arange(-1.0, 2.01, 0.1), 2):
            G = np.exp(-(Y ** 2 + (Z - z0) ** 2) / 5.2 ** 2); Ef = np.zeros_like(Em); Hf = np.zeros_like(Em)
            if pol == "TE": Ef[..., 0] = G; Hf[..., 1] = NOX * G
            else: Ef[..., 1] = G; Hf[..., 0] = -NOX * G
            c = 0.5 * (cx(Em, Hf) + np.conj(cx(Ef, Hm))); v = abs(c) ** 2 / (np.real(cx(Em, Hm)) * np.real(cx(Ef, Hf)))
            if v > best[0]: best = (float(v), float(z0))
        I = np.abs(Em) ** 2
        out.update(eta=best[0], z0=best[1], tefrac=float(I[..., 0].sum() / I.sum()), frac_below_box=float(I[:, z < -3.11].sum() / I.sum()))
        np.savez_compressed(sys.argv[8] if len(sys.argv) > 8 else f"/home/user/work/results/phase5_validation/swg_facet_meep/field_{pol}_r{int(res)}_{'sub' if sub else 'nosub'}.npz", y=y, z=z, **F)
out["sec"] = round(time.time() - t0, 1); out["t_init"] = round(t_init, 1)
if mp.am_master(): print("RESULT " + json.dumps(out, default=lambda o: [o.real, o.imag]), flush=True)
