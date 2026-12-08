# run_noise3.py - tolerant learners with the tolerance chosen from the training data (hold-out), plus tolerant EDSM
import csv, io, contextlib, random, multiprocessing as mp, tasks, run_noise as N
from run_experiments import run_family
from rpni_merging import RPNIMerger
from psm_variants import PSMBlueFringe
from run_noise2 import tol
import edsm_bluefringe as E
RHOS=[0,0.05,0.10,0.20]
def bacc_lists(acc,pos,neg):
    tp=sum(acc(s) for s in pos)/max(len(pos),1); tn=sum(not acc(s) for s in neg)/max(len(neg),1)
    return 50*(tp+tn)
# ---- tolerant EDSM: merge allowed if conflicts <= rho * labelled comparisons and agreements > conflicts
def tmerge(auto,r,b,rho):
    A={k:{"t":dict(v["t"]),"c":list(v["c"])} for k,v in auto.items()}
    parent={}
    def find(x):
        while x in parent: x=parent[x]
        return x
    agree=conf=0; work=[(r,b)]
    lab=lambda c:(1 if c[0]>c[1] else -1 if c[1]>c[0] else 0)
    while work:
        q1,q2=work.pop(); q1,q2=find(q1),find(q2)
        if q1==q2: continue
        l1,l2=lab(A[q1]["c"]),lab(A[q2]["c"])
        if l1 and l2:
            if l1==l2: agree+=1
            else: conf+=1
        A[q1]["c"]=[A[q1]["c"][0]+A[q2]["c"][0],A[q1]["c"][1]+A[q2]["c"][1]]
        parent[q2]=q1
        for s,t in A[q2]["t"].items():
            if s in A[q1]["t"]: work.append((A[q1]["t"][s],t))
            else: A[q1]["t"][s]=t
        del A[q2]
    if conf>rho*(agree+conf)+1e-9 or (conf>0 and agree<=conf): return None
    for v in A.values(): v["t"]={s:find(t) for s,t in v["t"].items()}
    return A,agree-conf,find
def edsm_tol(pos,neg,rho):
    auto={0:{"t":{},"c":[0,0]}}
    for ss,k in ((pos,0),(neg,1)):
        for s in ss:
            cur=0
            for ch in s:
                n=auto[cur]["t"].get(ch)
                if n is None: n=len(auto); auto[n]={"t":{},"c":[0,0]}; auto[cur]["t"][ch]=n
                cur=n
            auto[cur]["c"][k]+=1
    red=[0]
    while True:
        rs=set(red); blue=sorted({t for r in red for t in auto[r]["t"].values() if t not in rs})
        if not blue: break
        opts=[];promote=None
        for b in blue:
            c=[]
            for r in red:
                res=tmerge(auto,r,b,rho)
                if res is not None: c.append((res[1],r,b,res))
            if not c: promote=b;break
            opts+=c
        if promote is not None: red.append(promote);continue
        sc,r,b,(A,_,find)=max(opts,key=lambda o:(o[0],-o[1],-o[2]))
        auto=A; red=sorted({find(x) for x in red})
    B={k:{"t":v["t"],"l":(1 if v["c"][0]>v["c"][1] else -1 if v["c"][1]>v["c"][0] else 0)} for k,v in auto.items()}
    a=E.prune(B); return len(a),(lambda s:E.accepts(a,s))
def run_learner(name,rho,pos,neg):
    if name=="EDSM-tol": return edsm_tol(pos,neg,rho)
    base=RPNIMerger if name=="RPNI-tol" else PSMBlueFringe
    with contextlib.redirect_stdout(io.StringIO()):
        n,m,acc=run_family(tol(base,rho),pos,neg)
    return n,acc
def select(name,pos,neg,seed):
    rng=random.Random(seed); P=pos[:];Q=neg[:]; rng.shuffle(P); rng.shuffle(Q)
    kp=max(1,int(0.7*len(P))); kq=max(1,int(0.7*len(Q)))
    best=None
    for rho in RHOS:
        n,acc=run_learner(name,rho,P[:kp],Q[:kq]); v=bacc_lists(acc,P[kp:],Q[kq:])
        if best is None or v>best[0]+1e-9: best=(v,rho)
    return best[1]
T=None
def init():
    global T; T=tasks.gen_tasks(10); N.T=T
def work(i):
    t0=T[i]; out=[]
    for p in (0,5,10,20):
        t=N.noisy(t0,p)
        for name in ("RPNI-tol","PSM-BF-tol","EDSM-tol"):
            rho=select(name,t["pos"],t["neg"],hash(t0["name"])%1000+t0["seed"])
            n,acc=run_learner(name,rho,t["pos"],t["neg"])
            out.append(["noise3",f"{name} selected",t0["name"],t0["seed"],p,n,round(tasks.bacc(acc,t["test"]),3),rho])
            if name=="EDSM-tol" and p in(5,10,20):
                for r2 in (p/100,):
                    n,acc=run_learner(name,r2,t["pos"],t["neg"]); out.append(["noise3","EDSM-tol oracle",t0["name"],t0["seed"],p,n,round(tasks.bacc(acc,t["test"]),3),r2])
    return out
if __name__=="__main__":
    init(); rows=[]
    with mp.Pool(2,initializer=init) as pool:
        for k,rr in enumerate(pool.imap(work,range(len(T)),chunksize=1)): rows+=rr; print(k,flush=True)
    with open("noise3_results.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["Group","Config","Benchmark","Seed","NoisePct","Final States","Acc","Rho"]); w.writerows(rows)
    print("ok",len(rows))
