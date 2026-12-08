# run_hyb.py - Paper 2: evidence-gated hybrid (EDSM evidence when agree>=tau, PSM score otherwise), tolerance rho and gate tau chosen by 70/30 hold-out.
# Same tasks/noise as the earlier studies: SMALL = 60 training strings (seeds 1030-1059, noise 0/5/10/20), LARGE = 300 strings (seeds 1060-1079, noise 0/10/20).
import csv,os,sys,time,zlib,random,multiprocessing as mp
import standard_benchmarks as sb
import tasks,fastlearn as F,fasttol as FT,fasthyb as H
import run_noise_study as N
CAP=60; RHOS=[0,0.05,0.10,0.20]; TAUS=[1,2,4,8,10**9]
def run(pos,neg,rho,tau):
    F.DEADLINE[0]=time.time()+CAP
    try: return H.edsm_hyb(pos,neg,rho,tau)
    except TimeoutError: return None
    finally: F.DEADLINE[0]=None
def select(pos,neg,seed):
    rng=random.Random(seed); P=pos[:];Q=neg[:]; rng.shuffle(P); rng.shuffle(Q)
    kp=max(1,int(.7*len(P))); kq=max(1,int(.7*len(Q))); best=None
    for rho in RHOS:
        for tau in TAUS:
            r=run(P[:kp],Q[:kq],rho,tau)
            v=-1 if r is None else N.bl(lambda s:F.accepts(r[0],r[1],s),P[kp:],Q[kq:])
            if best is None or v>best[0]+1e-9: best=(v,rho,tau)
    return best[1],best[2]
TS=None
def init():
    global TS
    TS=[]
    # small: noise study tasks
    old={(t["name"],t["seed"]) for t in tasks.gen_tasks(30)}
    for t in tasks.gen_tasks(60):
        if (t["name"],t["seed"]) not in old: TS.append(("small",t,[0,5,10,20]))
    sb.N_POS=sb.N_NEG=150
    old={(t["name"],t["seed"]) for t in tasks.gen_tasks(60)}
    for t in tasks.gen_tasks(80):
        if (t["name"],t["seed"]) not in old: TS.append(("large",t,[0,10,20]))
def key(i): return (TS[i][0],TS[i][1]["name"],TS[i][1]["seed"])
def work(i):
    sz,t0,noise=TS[i]; out=[]
    if sz=="large": sb.N_POS=sb.N_NEG=150
    for p in noise:
        t=N.noisy(t0,p); t1=time.time()
        rho,tau=select(t["pos"],t["neg"],zlib.crc32(f'{t0["name"]}|{t0["seed"]}|{p}|hyb'.encode()))
        r=run(t["pos"],t["neg"],rho,tau); sec=round(time.time()-t1,1)
        if r is None: out.append(["Hybrid-tol",sz,t0["name"],t0["seed"],p,"","",rho,tau,"TIMEOUT",sec])
        else: out.append(["Hybrid-tol",sz,t0["name"],t0["seed"],p,F.nstates(r[0],r[1],True),round(tasks.bacc(lambda s:F.accepts(r[0],r[1],s),t["test"]),2),rho,tau,"ok",sec])
    return out
if __name__=="__main__":
    Hd=["Learner","Size","Benchmark","Seed","NoisePct","States","BalancedAcc","Rho","Tau","Status","Seconds"]
    init(); jobs=list(range(len(TS)))
    if "test" in sys.argv: jobs=[0,len(jobs)//3,len(jobs)-1]
    rows=[];done=set();fn="hyb_partial.csv"
    if os.path.exists(fn) and "test" not in sys.argv:
        with open(fn,newline="") as f:
            rd=csv.reader(f);next(rd)
            for r in rd: rows.append(r);done.add((r[1],r[2],int(r[3])))
    todo=[i for i in jobs if key(i) not in done]
    print(len(jobs),"tasks,",len(done),"already done,",len(todo),"to run",flush=True)
    with mp.Pool(max(1,min(6,(os.cpu_count() or 2)-1)),initializer=init) as pool:
        for k,rr in enumerate(pool.imap_unordered(work,todo,chunksize=1)):
            rows+=rr;print("finished",k+1,"of",len(todo),flush=True)
            if "test" not in sys.argv:
                with open(fn,"w",newline="") as f: w=csv.writer(f);w.writerow(Hd);w.writerows(rows)
    out="hyb_test.csv" if "test" in sys.argv else "hyb_results.csv"
    with open(out,"w",newline="") as f: w=csv.writer(f);w.writerow(Hd);w.writerows(rows)
    print("ALL DONE. Send me",out)
