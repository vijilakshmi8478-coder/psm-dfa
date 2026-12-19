import csv, collections, statistics as st
from scipy import stats
rows=[r for r in csv.DictReader(open('protocol_results.csv')) if r['TimedOut']=='0']
print(len(rows),'rows; timeouts excluded:',sum(1 for r in csv.DictReader(open('protocol_results.csv')) if r['TimedOut']=='1'))
d=collections.defaultdict(dict)
for r in rows: d[(r['Benchmark'],r['Seed'],r['Protocol'],int(r['N']),int(r['NoisePct']))][r['Learner']]=float(r['BalancedAcc'])
L=('rpni','edsm_h','psm_h')
def gap(b,s,p,N,n):
    v=d.get((b,s,p,N,n),{}); return v['psm_h']-v['edsm_h'] if len(v)==3 else None
cells=[(N,n) for N in (60,100,200) for n in (0,10)]
res=[]
print('\nmean accuracy by protocol: RPNI / EDSM-h / PSM-h   (gap = PSM-EDSM)')
for N,n in cells:
    line=f'N={N:3d} noise={n:2d} '
    means={}
    for p in 'ABCD':
        v=[x for k,x in d.items() if k[2]==p and k[3]==N and k[4]==n and len(x)==3]
        m=[st.mean(x[l] for x in v) for l in L]; means[p]=m
        line+=f'| {p}: {m[0]:.1f}/{m[1]:.1f}/{m[2]:.1f} gap {m[2]-m[1]:+.1f} '
    keys=sorted({(k[0],k[1]) for k in d})
    diffs=[]
    for b,s in keys:
        ga=gap(b,s,'A',N,n); gb=gap(b,s,'B',N,n)
        if ga is not None and gb is not None: diffs.append(ga-gb)
    pv=stats.wilcoxon(diffs).pvalue if any(x!=0 for x in diffs) else 1.0
    rk=lambda m: tuple(sorted(range(3),key=lambda i:-m[i]))
    res.append((N,n,st.mean(diffs),pv,rk(means['A'])!=rk(means['B'])))
    print(line)
order=sorted(range(len(res)),key=lambda i:res[i][3]); m=len(res); holm=[0]*m; run=0
for rank,i in enumerate(order):
    run=max(run,min(1,res[i][3]*(m-rank))); holm[i]=run
print('\nA vs B: difference of PSM-EDSM gap (A minus B), Wilcoxon, Holm')
ok=0
for i,(N,n,md,p,diff) in enumerate(res):
    c1=abs(md)>=3.0 and holm[i]<.05; c2=diff; ok+=(c1 and c2)
    print(f'N={N:3d} noise={n:2d}  diff={md:+.2f}  p={p:.4f} holm={holm[i]:.4f}  (i)={c1} (ii) order differs={c2}')
print('\ncells passing both:',ok,'-> GATE','PASS' if ok>=2 else 'FAIL')
