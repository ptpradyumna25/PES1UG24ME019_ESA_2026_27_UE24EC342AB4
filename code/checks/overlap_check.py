import sys, re, glob, fitz, collections
import os; W = int(os.environ.get("W", 8))
def words(t):
    t = t.lower().replace('-\n', '').replace('\n', ' ')
    return re.findall(r"[a-z]+(?:'[a-z]+)?", t)
def pdftext(p, a=0, b=None):
    d = fitz.open(p); b = len(d) if b is None else b
    return ' '.join(d[i].get_text() for i in range(a, b))
rep = sys.argv[1]
d = fitz.open(rep); txt = ' '.join(pg.get_text() for pg in d)
i = txt.find('References'); j = txt.find('A Derivations') if 'A Derivations' in txt else txt.find('Derivations', i)
body = txt[:i] + ' ' + txt[j:]
rw = words(body); N = len(rw)
srcs = sys.argv[2:]
tot = set()
for s in srcs:
    sw = words(pdftext(s))
    sh = set(tuple(sw[k:k+W]) for k in range(len(sw)-W+1))
    hit = set(k for k in range(N-W+1) if tuple(rw[k:k+W]) in sh)
    cov = set(); [cov.update(range(k, k+W)) for k in hit]
    tot |= cov
    runs = []; k = 0; hs = sorted(hit)
    for k in hs:
        if runs and k == runs[-1][1] + 1: runs[-1][1] = k
        else: runs.append([k, k])
    print(f"{len(cov)/N*100:5.2f}%  {s.split('/')[-1][:60]}")
    for a, b in runs:
        print("      ", ' '.join(rw[a:b+W]))
print(f"TOTAL words covered by any 8-word match: {len(tot)/N*100:.2f}% of {N}")
