import csv, json, math, statistics as st, collections
from scipy.stats import wilcoxon, t as tt
S=list(csv.DictReader(open('sens_results.csv')))+list(csv.DictReader(open('extra_results.csv')))
NAME={"RPNI":"RPNI","PSM red/blue":"PSM red/blue","PSM blue-fringe (default)":"PSM blue-fringe","EDSM":"EDSM","EDSM+PSM tie-break (H1)":"EDSM+PSM"}
M6=list(NAME)
acc=collections.defaultdict(dict); sta=collections.defaultdict(dict)
for r in S:
    k=(r['Benchmark'],int(r['Seed']))
    acc[k][r['Config']]=float(r['Held-out Balanced Acc (%)']); sta[k][r['Config']]=int(r['Final States'])
bench=list(dict.fromkeys(k[0] for k in acc)); keys=list(acc)
def ci(x): return tt.ppf(.975,len(x)-1)*st.stdev(x)/math.sqrt(len(x)) if len(x)>1 and st.stdev(x)>0 else 0.0
def pw(a,b,ks,thr=0.5):
    d=[acc[k][a]-acc[k][b] for k in ks]; w=sum(x>thr for x in d); l=sum(x<-thr for x in d)
    try: p=wilcoxon(d).pvalue
    except Exception: p=1.0
    if math.isnan(p): p=1.0
    return w,len(d)-w-l,l,st.mean(d),p
def holm(ps):
    o=sorted(range(len(ps)),key=lambda i:ps[i]); adj=[0]*len(ps); m=len(ps); run=0
    for r,i in enumerate(o): run=max(run,min(1,(m-r)*ps[i])); adj[i]=run
    return adj
out={}
# Table: accuracy per benchmark, 6 methods (mean ± CI) over 30 samples
rows=[]
for b in bench:
    ks=[k for k in keys if k[0]==b]
    rows.append([b]+[f"{st.mean(acc[k][m] for k in ks):.1f} ± {ci([acc[k][m] for k in ks]):.1f}" for m in M6])
out['acc30']=rows
rows=[]
for b in bench:
    ks=[k for k in keys if k[0]==b]
    rows.append([b]+[f"{st.mean(sta[k][m] for k in ks):.1f}" for m in M6])
out['states30']=rows
# per-benchmark paired tests with Holm
comp=[("PSM blue-fringe (default)","RPNI"),("PSM blue-fringe (default)","EDSM"),("EDSM+PSM tie-break (H1)","EDSM")]
tab=[]
P={c:[pw(c[0],c[1],[k for k in keys if k[0]==b])  for b in bench] for c in comp}
H={c:holm([x[4] for x in P[c]]) for c in comp}
for i,b in enumerate(bench):
    row=[b]
    for c in comp:
        w,t,l,md,p=P[c][i]; row+= [f"{md:+.1f}", f"{H[c][i]:.3f}" if H[c][i]>=0.001 else "<0.001"]
    tab.append(row)
out['perbench']=tab
# pooled paired comparisons
allc=[("PSM blue-fringe (default)","RPNI"),("PSM red/blue","RPNI"),("EDSM","RPNI"),("PSM blue-fringe (default)","EDSM"),("EDSM+PSM tie-break (H1)","EDSM"),("EDSM+PSM tie-break (H1)","PSM blue-fringe (default)")]
rows=[]
for a,b in allc:
    w,t,l,md,p=pw(a,b,keys); rows.append([f"{NAME[a]} vs {NAME[b]}",f"{w} / {t} / {l}",f"{md:+.2f}",f"{p:.4f}" if p>=1e-4 else "< 0.0001"])
out['pooled']=rows
# sensitivity & controls (PSM blue-fringe only)
sens=[]
cfgs=list(dict.fromkeys(r['Config'] for r in S))
want=["PSM blue-fringe (default)","gamma=0.0","gamma=0.5","gamma=1.0","gamma=2.0","d_max=0","d_max=1","d_max=2","d_max=6","lambda=0.0","lambda=0.3","lambda=1.0","weights equal","weights TS only","weights TC only","weights no TM","constant score (no ranking)","random score"]
for c in want:
    allm=st.mean(acc[k][c] for k in keys); stm=st.mean(sta[k][c] for k in keys)
    pb=[st.mean(acc[k][c] for k in keys if k[0]==b) for b in bench]
    sens.append([c,f"{allm:.1f}",f"{stm:.1f}"]+[f"{x:.1f}" for x in pb])
out['sens']=sens; out['bench']=bench
# global means
out['global']={NAME[m]:(round(st.mean(acc[k][m] for k in keys),1),round(st.mean(sta[k][m] for k in keys),1)) for m in M6}
json.dump(out,open('tables_v2.json','w'),indent=1)
for k,v in out.items():
    print("==",k)
    if isinstance(v,list):
        for r in v: print(r)
    else: print(v)
