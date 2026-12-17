import sys, time, numpy as np; sys.path.insert(0, "/home/user/work/code/phase5")
import fdms as F, geom as G
hf = float(sys.argv[1]); pol = sys.argv[2]; bc = "000A" if pol == "TE" else "000S"
yn, zn = F.make_grid(sub=False, hf=hf); g = F.Grid(yn, zn)
for N in map(int, sys.argv[3].split(",")):
    t = time.time()
    nL, EL, HL = F.solve(g, G.bl(0.15, 0.81, 0), N, sub=False, nguess=float(sys.argv[4]), bc=bc)
    nR, ER, HR = F.solve(g, G.bl(0.15, 0.81, 0.18), N, sub=False, nguess=float(sys.argv[4]), bc=bc)
    iL, iR = F.fundamental(nL, EL, g, pol), F.fundamental(nR, ER, g, pol)
    ov = F.overlap_power(EL[iL], HL[iL], ER[iR], HR[iR], g.dA)
    S = F.interface(EL, HL, ER, HR, g.dA)
    print(N, "nL", np.round(nL[iL].real, 4), "nR", np.round(nR[iR].real, 4), "lowest", round(nL.real.min(), 3), "overlap dB", round(-10*np.log10(ov), 4), "EME T dB", round(-10*np.log10(abs(S[2][iR, iL])**2), 4), "R", round(abs(S[0][iL, iL])**2, 5), round(time.time()-t, 1), "s", flush=True)
