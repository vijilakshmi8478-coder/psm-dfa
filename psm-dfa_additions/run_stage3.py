# run_stage3.py - tolerant HYBRID: EDSM label evidence (conflicts tolerated up to rho) + PSM score.
#  "HYB-tol (evidence, PSM)": rank by evidence score, PSM breaks ties
#  "HYB-tol (PSM, evidence)": rank by PSM, evidence breaks ties (among merges the tolerance allows)
# Same 100 tasks (seeds 31-40) and same hold-out selection of rho as run_stage1.py.
import csv, os, zlib, random, multiprocessing as mp, tasks, run_noise as N
import run_noise3 as R3, edsm_bluefringe as E, hybrid as H
def lab(c): return 1 if c[0]>c[1] else -1 if c[1]>c[0] else 0
def tmerge(auto,r,b,rho):
    A={k:{"t":dict(v["t"]),"c":list(v["c"])} for k,v in auto.items()}
    parent={}
    def find(x):
        while x in parent: x=parent[x]
        return x
    agree=conf=0; work=[(r,b)]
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
def hyb_tol(pos,neg,rho,mode):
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
        for v in auto.values(): v["l"]=lab(v["c"])
        rs=set(red); blue=sorted({t for r in red for t in auto[r]["t"].values() if t not in rs})
        if not blue: break
        opts=[];promote=None
        for b in blue:
            c=[]
            for r in red:
                res=tmerge(auto,r,b,rho)
                if res is not None:
                    ps=H.psm_score(auto,r,b)
                    key=(res[1],ps) if mode=="ev" else (ps,res[1])
                    c.append((key,r,b,res))
            if not c: promote=b;break
            opts+=c
        if promote is not None: red.append(promote);continue
        key,r,b,(A,_,find)=max(opts,key=lambda o:(o[0],-o[1],-o[2]))
        auto=A; red=sorted({find(x) for x in red})
    B={k:{"t":v["t"],"l":lab(v["c"])} for k,v in auto.items()}
    a=E.prune(B); return len(a),(lambda s:E.accepts(a,s))
def select(mode,pos,neg,seed):
    rng=random.Random(seed);P=pos[:];Q=neg[:];rng.shuffle(P);rng.shuffle(Q)
    kp=max(1,int(.7*len(P)));kq=max(1,int(.7*len(Q)));best=None
    for rho in R3.RHOS:
        n,acc=hyb_tol(P[:kp],Q[:kq],rho,mode);v=R3.bacc_lists(acc,P[kp:],Q[kq:])
        if best is None or v>best[0]+1e-9:best=(v,rho)
    return best[1]
NAMES={"ev":"HYB-tol (evidence,PSM)","psm":"HYB-tol (PSM,evidence)"}
T=None
def init():
    global T
    old={(t["name"],t["seed"]) for t in tasks.gen_tasks(30)}
    T=[t for t in tasks.gen_tasks(40) if (t["name"],t["seed"]) not in old]
def work(i):
    t0=T[i];out=[]
    for p in (0,5,10,20):
        t=N.noisy(t0,p)
        for mode in NAMES:
            sd=zlib.crc32(f'{t0["name"]}|{t0["seed"]}|{p}|{mode}'.encode())
            rho=select(mode,t["pos"],t["neg"],sd)
            n,acc=hyb_tol(t["pos"],t["neg"],rho,mode)
            out.append(["stage3",NAMES[mode],t0["name"],t0["seed"],p,n,round(tasks.bacc(acc,t["test"]),3),rho])
    return out
if __name__=="__main__":
    init();H_=["Group","Config","Benchmark","Seed","NoisePct","Final States","Acc","Param"]
    rows=[];done=set()
    if os.path.exists("stage3_partial.csv"):
        with open("stage3_partial.csv",newline="") as f:
            rd=csv.reader(f);next(rd)
            for r in rd: rows.append(r);done.add((r[2],int(r[3])))
    todo=[i for i,t in enumerate(T) if (t["name"],t["seed"]) not in done]
    print(len(T),"tasks,",len(done),"already done,",len(todo),"to run",flush=True)
    with mp.Pool(max(1,min(6,(os.cpu_count() or 2)-1)),initializer=init) as pool:
        for k,rr in enumerate(pool.imap_unordered(work,todo,chunksize=1)):
            rows+=rr;print("finished",k+1,"of",len(todo),flush=True)
            with open("stage3_partial.csv","w",newline="") as f:
                w=csv.writer(f);w.writerow(H_);w.writerows(rows)
    with open("stage3_results.csv","w",newline="") as f:
        w=csv.writer(f);w.writerow(H_);w.writerows(rows)
    print("ALL DONE. Send me stage3_results.csv")
