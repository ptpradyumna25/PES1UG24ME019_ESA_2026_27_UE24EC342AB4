import sys
p = sys.argv[1]; s = open(p).read()
s = s.replace('N = int(sys.argv[4]); OUT = sys.argv[5]\n',
 'N = int(sys.argv[4]); OUT = sys.argv[5]\nWS = float(sys.argv[6]) if len(sys.argv) > 6 else 0.45   # SWG block width (um)\nWT = float(sys.argv[7]) if len(sys.argv) > 7 else 0.45   # input/output solid strip width (um)\n')
s = s.replace('tag = f"{case}_N{N}_{pol}_r{int(res)}"', 'tag = f"{case}_N{N}_{pol}_r{int(res)}" + ("" if (WS == 0.45 and WT == 0.45) else f"_W{int(round(WS*1e3))}_s{int(round(WT*1e3))}")')
s = s.replace('size=mp.Vector3(xa - x0 + dpml, 0.45, H)', 'size=mp.Vector3(xa - x0 + dpml, WT, H)')
s = s.replace('size=mp.Vector3(blk, 0.45, H)', 'size=mp.Vector3(blk, WS, H)')
s = s.replace('size=mp.Vector3(sx / 2 - xb, 0.45, H)', 'size=mp.Vector3(sx / 2 - xb, WT, H)')
open(p, 'w').write(s); print("patched", s.count("WS"), s.count("WT"))
