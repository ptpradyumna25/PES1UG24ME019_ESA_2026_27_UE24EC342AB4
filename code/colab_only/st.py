import json,glob,subprocess
for f in ("/content/out/conv_A.log","/content/out/conv_B.log","/content/out/conv_C.log"):
    try: L=open(f).read().splitlines()
    except FileNotFoundError: continue
    for l in L:
        if l.startswith("{"):
            d=json.loads(l); print(d["name"], "n %.5f"%d.get("neff",d.get("nB",0)), "eta", d.get("eta"), "leak %.4g"%d.get("leak_dBmm",0), "band", d.get("band"), d.get("error",""), d["sec"])
        else: print(l)
print(subprocess.run("date -u; tail -4 /content/out/fdtd/queue3.log; cat /content/out/fdtd/queue4.log; grep -c nB /content/out/sens_swg.log; tail -1 /content/out/sens_swg.log | cut -c1-200", shell=True, capture_output=True, text=True).stdout)
