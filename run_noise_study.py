# run_noise_study.py - Paper 2 noise study on the verified fast learners (Tomita 1-7 + random DFAs n=4/8/12).
# New seeds 1030..1059 (30 per benchmark = 300 tasks) x label noise 0/5/10/20 %. Test labels clean.
# Learners: RPNI, EDSM, PSM-BF (strict) and RPNI-tol, EDSM-tol, PSM-BF-tol (tolerance chosen by 70/30 hold-out from {0,.05,.10,.20}).
import csv,os,sys,time,zlib,random,multiprocessing as mp,tasks,fastlearn as F,fasttol as FT
RHOS=[0,0.05,0.10,0.20]; NOISE=[0,5,10,20]; NSEEDS=30
def noisy(t,p):
    if p==0: return t
    rng=random.Random(f'{t["name"]}|{t["seed"]}|{p}'); pos=[];neg=[]
    for s,y in [(s,True) for s in t["pos"]]+[(s,False) for s in t["neg"]]:
        if rng.random()<p/100: y=not y
        (pos if y else neg).append(s)
    d=dict(t); d["pos"]=pos; d["neg"]=neg; return d
LEARN={"RPNI-tol":(lambda p,n,r:F.rpni(p,n,r),False),"PSM-BF-tol":(lambda p,n,r:F.psm_bf(p,n,r),False),"EDSM-tol":(lambda p,n,r:FT.edsm_tol(p,n,r),True)}
def bl(acc,pos,neg):
    tp=sum(acc(s) for s in pos)/max(len(pos),1); tn=sum(not acc(s) for s in neg)/max(len(neg),1); return 50*(tp+tn)
def select(nm,pos,neg,seed):
    f=LEARN[nm][0]; rng=random.Random(seed); P=pos[:];Q=neg[:]; rng.shuffle(P); rng.shuffle(Q)
    kp=max(1,int(.7*len(P))); kq=max(1,int(.7*len(Q))); best=None
    for rho in RHOS:
        T,l=f(P[:kp],Q[:kq],rho); v=bl(lambda s:F.accepts(T,l,s),P[kp:],Q[kq:])
        if best is None or v>best[0]+1e-9: best=(v,rho)
    return best[1]
T0=None
def init():
    global T0
    old={(t["name"],t["seed"]) for t in tasks.gen_tasks(30)}
    T0=[t for t in tasks.gen_tasks(30+NSEEDS) if (t["name"],t["seed"]) not in old]
def work(i):
    t0=T0[i]; out=[]
    for p in NOISE:
        t=noisy(t0,p)
        def add(nm,aug,T,l,rho): out.append([nm,t0["name"],t0["seed"],p,F.nstates(T,l,aug),round(tasks.bacc(lambda s:F.accepts(T,l,s),t["test"]),2),rho])
        T,l=F.rpni(t["pos"],t["neg"]); add("RPNI",False,T,l,0)
        T,l=F.edsm(t["pos"],t["neg"]); add("EDSM",True,T,l,0)
        T,l=F.psm_bf(t["pos"],t["neg"]); add("PSM-BF",False,T,l,0)
        for nm,(f,aug) in LEARN.items():
            rho=select(nm,t["pos"],t["neg"],zlib.crc32(f'{t0["name"]}|{t0["seed"]}|{p}|{nm}'.encode()))
            T,l=f(t["pos"],t["neg"],rho); add(nm,aug,T,l,rho)
    return out
if __name__=="__main__":
    H=["Learner","Benchmark","Seed","NoisePct","States","BalancedAcc","Rho"]
    init(); jobs=list(range(len(T0)))
    if "test" in sys.argv: jobs=jobs[:2]
    rows=[];done=set();fn="noise_partial.csv"
    if os.path.exists(fn) and "test" not in sys.argv:
        with open(fn,newline="") as f:
            rd=csv.reader(f);next(rd)
            for r in rd: rows.append(r);done.add((r[1],int(r[2])))
    todo=[i for i in jobs if (T0[i]["name"],T0[i]["seed"]) not in done]
    print(len(jobs),"tasks,",len(done),"already done,",len(todo),"to run",flush=True)
    with mp.Pool(max(1,min(6,(os.cpu_count() or 2)-1)),initializer=init) as pool:
        for k,rr in enumerate(pool.imap_unordered(work,todo,chunksize=1)):
            rows+=rr;print("finished",k+1,"of",len(todo),flush=True)
            if "test" not in sys.argv:
                with open(fn,"w",newline="") as f: w=csv.writer(f);w.writerow(H);w.writerows(rows)
    out="noise_test.csv" if "test" in sys.argv else "noise_results.csv"
    with open(out,"w",newline="") as f: w=csv.writer(f);w.writerow(H);w.writerows(rows)
    print("ALL DONE. Send me",out)
