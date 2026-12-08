# run_large.py - Paper 2, larger-sample check: same learners, 150 positive + 150 negative training strings (5x the noise study),
# 20 seeds per benchmark (seeds 1060..1079, new), label noise 0/10/20 %.  PSM-BF runs that need more than 60 s are recorded as TIMEOUT.
import csv,os,sys,time,zlib,random,multiprocessing as mp
import standard_benchmarks as sb
sb.N_POS=150; sb.N_NEG=150
import tasks,fastlearn as F,fasttol as FT,fastbs as B
import run_noise_study as N
CAP=60; NSEEDS=20; NOISE=[0,10,20]
LEARN={"RPNI-tol":(lambda p,n,r:F.rpni(p,n,r),N.RHOS,False),"EDSM-tol":(lambda p,n,r:FT.edsm_tol(p,n,r),N.RHOS,False),
       "PSM-BF-tol":(lambda p,n,r:F.psm_bf(p,n,r),N.RHOS,True),"BLUE*-hold":(lambda p,n,a:B.blue_star(p,n,a),[0.5,0.2,0.05,0.01],False)}
def run(f,pos,neg,par,limit):
    F.DEADLINE[0]=time.time()+CAP if limit else None
    try: return f(pos,neg,par)
    except TimeoutError: return None
    finally: F.DEADLINE[0]=None
def select(nm,pos,neg,seed):
    f,grid,limit=LEARN[nm]; rng=random.Random(seed); P=pos[:];Q=neg[:]; rng.shuffle(P); rng.shuffle(Q)
    kp=int(.7*len(P)); kq=int(.7*len(Q)); best=None
    for g in grid:
        r=run(f,P[:kp],Q[:kq],g,limit)
        v=-1 if r is None else N.bl(lambda s:F.accepts(r[0],r[1],s),P[kp:],Q[kq:])
        if best is None or v>best[0]+1e-9: best=(v,g)
    return best[1]
T0=None
def init():
    global T0
    old={(t["name"],t["seed"]) for t in tasks.gen_tasks(60)}
    T0=[t for t in tasks.gen_tasks(60+NSEEDS) if (t["name"],t["seed"]) not in old]
def work(i):
    t0=T0[i]; out=[]
    for p in NOISE:
        t=N.noisy(t0,p)
        for nm,(f,grid,limit) in LEARN.items():
            t1=time.time()
            g=select(nm,t["pos"],t["neg"],zlib.crc32(f'{t0["name"]}|{t0["seed"]}|{p}|{nm}'.encode()))
            r=run(f,t["pos"],t["neg"],g,limit); sec=round(time.time()-t1,1)
            if r is None: out.append([nm,t0["name"],t0["seed"],p,"",'',g,"TIMEOUT",sec,len(t["pos"])+len(t["neg"])])
            else: out.append([nm,t0["name"],t0["seed"],p,F.nstates(r[0],r[1],limit),round(tasks.bacc(lambda s:F.accepts(r[0],r[1],s),t["test"]),2),g,"ok",sec,len(t["pos"])+len(t["neg"])])
    return out
if __name__=="__main__":
    H=["Learner","Benchmark","Seed","NoisePct","States","BalancedAcc","Param","Status","Seconds","TrainStrings"]
    init(); jobs=list(range(len(T0)))
    if "test" in sys.argv: jobs=[0,len(jobs)//2,len(jobs)-1]
    rows=[];done=set();fn="large_partial.csv"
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
    out="large_test.csv" if "test" in sys.argv else "large_results.csv"
    with open(out,"w",newline="") as f: w=csv.writer(f);w.writerow(H);w.writerows(rows)
    print("ALL DONE. Send me",out)
