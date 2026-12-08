# run_cross.py - Paper 2, crossover study: where does tolerant PSM-BF stop beating tolerant EDSM?
# Same tasks as the noise study (first 20 seeds of each benchmark), training sizes 100, 150, 200 strings (50/75/100 per class), noise 0/10/20 %.
# Learners: EDSM-tol, PSM-BF-tol (rho chosen by 70/30 hold-out from {0,.05,.10,.20}); PSM-BF runs over 60 s are recorded as TIMEOUT.
import csv,os,sys,time,zlib,random,multiprocessing as mp
import standard_benchmarks as sb
import tasks,fastlearn as F,fasttol as FT
import run_noise_study as N
CAP=60; NOISE=[0,10,20]; SIZES=[50,75,100]
LEARN={"EDSM-tol":(lambda p,n,r:FT.edsm_tol(p,n,r),False),"PSM-BF-tol":(lambda p,n,r:F.psm_bf(p,n,r),True)}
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
    return best[1]
TS=None
def init():
    global TS
    TS=[]
    old={(t["name"],t["seed"]) for t in tasks.gen_tasks(30)}
    for k in SIZES:
        sb.N_POS=sb.N_NEG=k
        L=[t for t in tasks.gen_tasks(60) if (t["name"],t["seed"]) not in old]
        cnt={}
        for t in L:
            cnt[t["name"]]=cnt.get(t["name"],0)+1
            if cnt[t["name"]]<=20: TS.append((2*k,t))
def key(i): return (TS[i][0],TS[i][1]["name"],TS[i][1]["seed"])
def work(i):
    size,t0=TS[i]; out=[]
    for p in NOISE:
        t=N.noisy(t0,p)
        for nm,(f,limit) in LEARN.items():
            t1=time.time(); g=select(nm,t["pos"],t["neg"],zlib.crc32(f'{t0["name"]}|{t0["seed"]}|{p}|{nm}|{size}'.encode()))
            r=run(f,t["pos"],t["neg"],g,limit); sec=round(time.time()-t1,1); n=len(t["pos"])+len(t["neg"])
            if r is None: out.append([nm,size,t0["name"],t0["seed"],p,"","",g,"TIMEOUT",sec,n])
            else: out.append([nm,size,t0["name"],t0["seed"],p,F.nstates(r[0],r[1],not limit),round(tasks.bacc(lambda s:F.accepts(r[0],r[1],s),t["test"]),2),g,"ok",sec,n])
    return out
if __name__=="__main__":
    Hd=["Learner","Size","Benchmark","Seed","NoisePct","States","BalancedAcc","Rho","Status","Seconds","TrainStrings"]
    init(); J=list(range(len(TS)))
    if "test" in sys.argv: J=[0,len(J)//2,len(J)-1]
    rows=[];done=set();fn="cross_partial.csv"
    if os.path.exists(fn) and "test" not in sys.argv:
        with open(fn,newline="") as f:
            rd=csv.reader(f);next(rd)
            for r in rd: rows.append(r);done.add((int(r[1]),r[2],int(r[3])))
    todo=[i for i in J if key(i) not in done]
    print(len(J),"tasks,",len(done),"already done,",len(todo),"to run",flush=True)
    with mp.Pool(max(1,min(6,(os.cpu_count() or 2)-1)),initializer=init) as pool:
        for k,rr in enumerate(pool.imap_unordered(work,todo,chunksize=1)):
            rows+=rr;print("finished",k+1,"of",len(todo),flush=True)
            if "test" not in sys.argv:
                with open(fn,"w",newline="") as f: w=csv.writer(f);w.writerow(Hd);w.writerows(rows)
    out="cross_test.csv" if "test" in sys.argv else "cross_results.csv"
    with open(out,"w",newline="") as f: w=csv.writer(f);w.writerow(Hd);w.writerows(rows)
    print("ALL DONE. Send me",out)
