import os, sys
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,'/content/code')
import esa_mpb as E
for w in (0.18,0.20,0.22,0.25,0.28,0.30):
    for pol in ('TE','TM'):
        m=E.solve2d([dict(yc=0,zc=0,w=w,t=0.22,n=E.NSI)],pol,cell=(20,20),res=48,nguess=1.6,zsym=True)
        print(w,pol,round(m['neff'],4),[round(x,3) for x in E.te_frac(m)], round(E.best_overlap(m,5.2)[0],3), flush=True)