# run_ctl.py - control for the selector study: two variants of tolerant EDSM (B: opposite tie-break, C: random tie-break) on exactly the same tasks as run_sel.py.
# (original header) can the hold-out choose between tolerant EDSM and tolerant PSM-BF for each task?
# For every task and noise level, both learners choose rho on a 70/30 hold-out; we record the hold-out score (V) and the test accuracy of each learner.
# Selector (fixed before the run): use the learner with the higher hold-out score, ties to EDSM-tol. Seeds are new (1060-1089 for the synthetic tasks).
# Part 1: Tomita 1-7 + random DFAs 4/8/12, 60/150/300 strings, noise 0/10/20 %, 10 new seeds per benchmark.  Part 2: Abbadingo-style random DFAs (16/32 states, c=12/20), noise 0/10 %, 10 seeds.
import csv,os,sys,time,zlib,random,multiprocessing as mp
import standard_benchmarks as sb
import tasks,fastlearn as F,fasttol as FT,absgen
import run_noise_study as N,ctlvar
CAP=60; SIZES=[30,75,150]; NSEEDS=10
LEARN={"EDSM-B":(lambda p,n,r:ctlvar.edsm_tol_var(p,n,r,"B"),False),"EDSM-C":(lambda p,n,r:ctlvar.edsm_tol_var(p,n,r,"C"),False)}
def run(f,pos,neg,par,limit):
    F.DEADLINE[0]=time.time()+CAP if limit else None
    try: return f(pos,neg,par)
    except TimeoutError: return None
    finally: F.DEADLINE[0]=None
def select(nm,pos,neg,seed):
    f,limit=LEARN[nm]; rng=random.Random(seed); P=pos[:];Q=neg[:]; rng.shuffle(P); rng.shuffle(Q)
    kp=max(1,int(.7*len(P))); kq=max(1,int(.7*len(Q))); best=None
    for g in N.RHOS:
        r=run(f,P[:kp],Q[:kq],g,limit)
        v=-1 if r is None else N.bl(lambda s:F.accepts(r[0],r[1],s),P[kp:],Q[kq:])
        if best is None or v>best[0]+1e-9: best=(v,g)
    return best
def bacc(r,test):
    tp=tn=P=Q=0
    for s,y in test:
        a=F.accepts(r[0],r[1],s)
        if y: P+=1;tp+=a
        else: Q+=1;tn+=not a
    return round(50*(tp/max(P,1)+tn/max(Q,1)),2)
JOBS=None
def init():
    global JOBS
    JOBS=[]
    old={(t["name"],t["seed"]) for t in tasks.gen_tasks(60)}
    for k in SIZES:
        sb.N_POS=sb.N_NEG=k
        cnt={}
        for t in tasks.gen_tasks(90):
            if (t["name"],t["seed"]) in old: continue
            cnt[t["name"]]=cnt.get(t["name"],0)+1
            if cnt[t["name"]]<=NSEEDS: JOBS.append(("syn",2*k,t,[0,10,20]))
    for n in [16,32]:
        for c in [12,20]:
            for s in range(NSEEDS):
                a=absgen.make(n,c*n,7000+s*100+n); a["name"]=f"Abb{n}"; a["seed"]=s; JOBS.append(("abb",c*n,a,[0,10]))
def key(i): j=JOBS[i]; return (j[0],j[1],j[2]["name"],j[2]["seed"])
def work(i):
    fam,size,t0,noises=JOBS[i]; out=[]
    for p in noises:
        t=N.noisy(t0,p)
        for nm,(f,limit) in LEARN.items():
            t1=time.time(); v,g=select(nm,t["pos"],t["neg"],zlib.crc32(f'{fam}|{t0["name"]}|{t0["seed"]}|{p}|{nm}|{size}'.encode()))
            r=run(f,t["pos"],t["neg"],g,limit); sec=round(time.time()-t1,1)
            if r is None: out.append([fam,size,t0["name"],t0["seed"],p,nm,g,round(v,2),"","TIMEOUT",sec])
            else: out.append([fam,size,t0["name"],t0["seed"],p,nm,g,round(v,2),bacc(r,t["test"]),"ok",sec])
    return out
if __name__=="__main__":
    Hd=["Family","Size","Benchmark","Seed","NoisePct","Learner","Rho","HoldoutV","TestBalancedAcc","Status","Seconds"]
    init(); J=list(range(len(JOBS)))
    if "test" in sys.argv: J=[0,1,100]
    rows=[];done=set();fn="ctl_partial.csv"
    if os.path.exists(fn) and "test" not in sys.argv:
        with open(fn,newline="") as f:
            rd=csv.reader(f);next(rd)
            for r in rd: rows.append(r);done.add((r[0],int(r[1]),r[2],int(r[3])))
    todo=[i for i in J if key(i) not in done]
    print(len(J),"tasks,",len(done),"already done,",len(todo),"to run",flush=True)
    with mp.Pool(max(1,min(6,(os.cpu_count() or 2)-1)),initializer=init) as pool:
        for k,rr in enumerate(pool.imap_unordered(work,todo,chunksize=1)):
            rows+=rr;print("finished",k+1,"of",len(todo),flush=True)
            if "test" not in sys.argv:
                with open(fn,"w",newline="") as f: w=csv.writer(f);w.writerow(Hd);w.writerows(rows)
    out="ctl_test.csv" if "test" in sys.argv else "ctl_results.csv"
    with open(out,"w",newline="") as f: w=csv.writer(f);w.writerow(Hd);w.writerows(rows)
    print("ALL DONE. Send me",out)
